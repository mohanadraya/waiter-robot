import time
import cv2
import yaml
import py_trees
import threading
from typing import Optional, Tuple, Any
from collections import deque

# local modules
from hw.serial_link import SerialLink
from vision.vision_gestures import GestureDetector, Gesture
from vision.vision_apriltags import TagDetector

# ================== robot state ==================
robot_state = {
    "table_number": None,   # table number for current job
    "food_loaded": False,   # food ready flag for current job
    "tag_detected": None,   # last detected AprilTag ID
    "at_table": False,      # robot docked at a table
    "at_base": True         # robot starts at kitchen/base
}

chef_ok_latched = False      # latch after chef thumbs-up
_last_ids = []               # for overlay

# shared queue lock (BT side). The bot has its own lock; this still reduces race risk.
_orders_lock = threading.Lock()

# ================== status printing ==================
_current_status: Optional[str] = None
_status_lock = threading.Lock()

def set_status(s: str):
    """Update and print status when it changes (and show on video overlay)."""
    global _current_status
    with _status_lock:
        if s != _current_status:
            _current_status = s
            print(f"[STATE] {s}")
# ================== serial helper ==================
def wait_event(link: SerialLink, name: str, timeout: float = 10.0) -> bool:
    """Wait for EV,<name>[,val] from Arduino within timeout seconds."""
    t0 = time.time()
    while time.time() - t0 < timeout:
        ev, val = link.get_event(timeout=0.1)
        if ev == name:
            return True
    return False

# ================== camera wrapper ==================
class SharedCamera:
    """
    Shared camera wrapper:
    - read() updates last frame and gray version
    - get_frame()/get_gray() accessors for behaviours
    """
    def __init__(self, index: int, width: int, height: int, fps: Optional[int] = None):
        self.cap = cv2.VideoCapture(index)
        if width:  self.cap.set(cv2.CAP_PROP_FRAME_WIDTH,  width)
        if height: self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        if fps:    self.cap.set(cv2.CAP_PROP_FPS,          fps)
        self.last_frame = None
        self.last_gray  = None

    def read(self) -> Tuple[bool, Optional[Any]]:
        ok, frame = self.cap.read()
        if ok:
            self.last_frame = frame
            try:
                self.last_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            except Exception:
                self.last_gray = None
        return ok, frame

    def get_frame(self):
        return self.last_frame

    def get_gray(self):
        return self.last_gray

    def release(self):
        try:
            self.cap.release()
        except Exception:
            pass

# ================== behaviours ==================
class WaitForChefThumbsUp(py_trees.behaviour.Behaviour):
    """
    Wait for chef thumbs-up with simple debounce and latch.
    After latched once, this node stays SUCCESS until explicitly reset at kitchen.
    """
    def __init__(self, cam: SharedCamera, needed_frames: int = 6, min_wait_ms: int = 300):
        super().__init__("WaitForChefThumbsUp")
        self.cam = cam
        self.gd = GestureDetector()
        self.needed = needed_frames
        self.min_wait_ms = min_wait_ms
        self.counter = 0
        self.t0 = 0

    def initialise(self):
        self.counter = 0
        self.t0 = int(time.time() * 1000)

    def update(self):
        global chef_ok_latched
        set_status("waiting for chef ok")

        if chef_ok_latched:
            return py_trees.common.Status.SUCCESS

        frame = self.cam.get_frame()
        if frame is None:
            return py_trees.common.Status.RUNNING

        if int(time.time()*1000) - self.t0 < self.min_wait_ms:
            return py_trees.common.Status.RUNNING

        try:
            g = self.gd.detect(frame)
            if g == Gesture.THUMBS_UP:
                self.counter += 1
            else:
                if self.counter > 0:
                    self.counter -= 1
        except Exception:
            if self.counter > 0:
                self.counter -= 1

        if self.counter >= self.needed:
            chef_ok_latched = True
            print("[VISION] Thumbs-up latched ?")
            return py_trees.common.Status.SUCCESS

        return py_trees.common.Status.RUNNING

class DequeueNextOrder(py_trees.behaviour.Behaviour):
    """
    If no active job and there is an order in the FIFO queue, pop it and set robot_state.
    Otherwise FAIL so Selector will fall back to Idle.
    """
    def __init__(self, name="DequeueNextOrder"):
        super().__init__(name)

    def update(self):
        if robot_state.get("table_number") is not None:
            return py_trees.common.Status.SUCCESS

        order = None
        with _orders_lock:
            q = robot_state.get("orders", None)
            if isinstance(q, deque) and len(q) > 0:
                order = q.popleft()

        if order is None:
            set_status("no pending orders")
            return py_trees.common.Status.FAILURE

        robot_state["table_number"] = int(order["table_number"])
        robot_state["food_loaded"]  = True
        robot_state["tag_detected"] = None
        robot_state["at_table"]     = False
        robot_state["at_base"]      = False
        set_status(f"dequeued order -> table {robot_state['table_number']}")
        return py_trees.common.Status.SUCCESS


def _detect_apriltags_any(tagdet: TagDetector, gray):
    """Prefer detect_full(gray); fallback to detect_ids(gray)."""
    try:
        dets = tagdet.detect_full(gray)
        for d in dets:
            try:
                d["id"] = int(d["id"])
            except Exception:
                pass
        return dets
    except AttributeError:
        try:
            ids = tagdet.detect_ids(gray)
        except Exception:
            ids = []
        return [{"id": int(i), "corners": None} for i in ids]


def _draw_tags(frame, dets):
    """Draw green box & id if corners exist."""
    if frame is None:
        return
    for d in dets:
        pts = d.get("corners")
        if pts is not None:
            try:
                pts = pts.astype(int)
                for i in range(4):
                    p1 = tuple(pts[i]); p2 = tuple(pts[(i+1) % 4])
                    cv2.line(frame, p1, p2, (0, 255, 0), 2)
                cv2.putText(frame, f"id:{d['id']}", tuple(pts[0]),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
            except Exception:
                pass

class FollowAndDetect(py_trees.behaviour.Behaviour):
    """Send FOLLOW command and look for AprilTags while moving."""
    def __init__(self, link: SerialLink, tagdet: TagDetector, cam: SharedCamera, follow_speed: int):
        super().__init__("FollowAndDetect")
        self.link = link
        self.tagdet = tagdet
        self.cam = cam
        self.follow_speed = follow_speed

    def initialise(self):
        # Always re-arm FOLLOW on each entry (new order / re-entry).
        self.link.send('FOLLOW', self.follow_speed)

    def update(self):
        global _last_ids
        set_status("following line and searching for apriltag")

        frame = self.cam.get_frame()
        gray  = self.cam.get_gray()
        if gray is None or frame is None:
            return py_trees.common.Status.RUNNING

        dets = _detect_apriltags_any(self.tagdet, gray)
        _last_ids = [d["id"] for d in dets] if dets else []
        _draw_tags(frame, dets)

        if _last_ids:
            robot_state["tag_detected"] = int(_last_ids[0])
            print(f"[APRILTAG] Detected IDs: {_last_ids}")
            return py_trees.common.Status.SUCCESS

        return py_trees.common.Status.RUNNING

    def terminate(self, new_status):
        # Nothing special; keep it explicit in case you want to add STOP later.
        pass

class TagMatchesTable(py_trees.behaviour.Behaviour):
    """Check if detected AprilTag matches table number, then dock."""
    def __init__(self, link: SerialLink):
        super().__init__("TagMatchesTable")
        self.link = link

    def update(self):
        tn = robot_state["table_number"]
        td = robot_state["tag_detected"]
        try:
            if tn is not None: tn = int(tn)
            if td is not None: td = int(td)
        except Exception:
            pass

        if (tn is not None) and (td == tn):
            print(f"[APRILTAG] Match! tag={td} == table={tn}")
            set_status(f"correct tag found (ID={tn}) - docking")
            self.link.send('SEEK_RIGHT_MARK')
            if wait_event(self.link, 'REACHED_RIGHT_MARK', 30):
                robot_state["at_table"] = True
                self.link.send('STOP')
                return py_trees.common.Status.SUCCESS
            return py_trees.common.Status.RUNNING

        set_status("no correct tag - continue searching")
        return py_trees.common.Status.FAILURE


class DockAndWaitOK(py_trees.behaviour.Behaviour):
    """Turn and move to dock, then wait for OK gesture from customer."""
    def __init__(self, link: SerialLink, cam: SharedCamera):
        super().__init__("DockAndWaitOK")
        self.link = link
        self.cam = cam
        self.gd = GestureDetector()
        self.phase = 0

    def initialise(self):
        self.phase = 0

    def update(self):
        if self.phase == 0:
            set_status("turning toward the table")
            self.link.send('TURN', 'R', 90);  wait_event(self.link, 'DONE', 3)
            self.link.send('MOVE', 'F', 2000); wait_event(self.link, 'DONE', 5)
            self.phase = 1

        set_status("waiting customer ok")
        frame = self.cam.get_frame()
        if frame is None:
            return py_trees.common.Status.RUNNING
        try:
            g = self.gd.detect(frame)
            if g == Gesture.OK_SIGN:
                return py_trees.common.Status.SUCCESS
        except Exception:
            pass
        return py_trees.common.Status.RUNNING


class UndockAndResume(py_trees.behaviour.Behaviour):
    """Back up, turn, and resume following line."""
    def __init__(self, link: SerialLink, follow_speed: int):
        super().__init__("UndockAndResume")
        self.link = link
        self.follow_speed = follow_speed
        self.done = False

    def initialise(self):
        self.done = False

    def update(self):
        if not self.done:
            set_status("undocking and turning back to line")
            self.link.send('MOVE', 'B', 2000); wait_event(self.link, 'DONE', 5)
            self.link.send('TURN', 'L', 90);  wait_event(self.link, 'DONE', 3)
            self.link.send('FOLLOW', self.follow_speed)
            self.done = True
        return py_trees.common.Status.SUCCESS

class TagMatchesTable(py_trees.behaviour.Behaviour):
    """Check if detected AprilTag matches table number, then dock."""
    def __init__(self, link: SerialLink):
        super().__init__("TagMatchesTable")
        self.link = link

    def update(self):
        tn = robot_state["table_number"]
        td = robot_state["tag_detected"]
        try:
            if tn is not None: tn = int(tn)
            if td is not None: td = int(td)
        except Exception:
            pass

        if (tn is not None) and (td == tn):
            print(f"[APRILTAG] Match! tag={td} == table={tn}")
            set_status(f"correct tag found (ID={tn}) - docking")
            self.link.send('SEEK_RIGHT_MARK')
            if wait_event(self.link, 'REACHED_RIGHT_MARK', 30):
                robot_state["at_table"] = True
                self.link.send('STOP')
                return py_trees.common.Status.SUCCESS
            return py_trees.common.Status.RUNNING

        set_status("no correct tag - continue searching")
        return py_trees.common.Status.FAILURE


class DockAndWaitOK(py_trees.behaviour.Behaviour):
    """Turn and move to dock, then wait for OK gesture from customer."""
    def __init__(self, link: SerialLink, cam: SharedCamera):
        super().__init__("DockAndWaitOK")
        self.link = link
        self.cam = cam
        self.gd = GestureDetector()
        self.phase = 0

    def initialise(self):
        self.phase = 0

    def update(self):
        if self.phase == 0:
            set_status("turning toward the table")
            self.link.send('TURN', 'R', 90);  wait_event(self.link, 'DONE', 3)
            self.link.send('MOVE', 'F', 2000); wait_event(self.link, 'DONE', 5)
            self.phase = 1

        set_status("waiting customer ok")
        frame = self.cam.get_frame()
        if frame is None:
            return py_trees.common.Status.RUNNING
        try:
            g = self.gd.detect(frame)
            if g == Gesture.OK_SIGN:
                return py_trees.common.Status.SUCCESS
        except Exception:
            pass
        return py_trees.common.Status.RUNNING


class UndockAndResume(py_trees.behaviour.Behaviour):
    """Back up, turn, and resume following line."""
    def __init__(self, link: SerialLink, follow_speed: int):
        super().__init__("UndockAndResume")
        self.link = link
        self.follow_speed = follow_speed
        self.done = False

    def initialise(self):
        self.done = False

    def update(self):
        if not self.done:
            set_status("undocking and turning back to line")
            self.link.send('MOVE', 'B', 2000); wait_event(self.link, 'DONE', 5)
            self.link.send('TURN', 'L', 90);  wait_event(self.link, 'DONE', 3)
            self.link.send('FOLLOW', self.follow_speed)
            self.done = True
        return py_trees.common.Status.SUCCESS

class ReturnToKitchen(py_trees.behaviour.Behaviour):
    """Detect AprilTag ID=0 to return to kitchen and reset state/latches."""
    def __init__(self, link: SerialLink, tagdet: TagDetector, cam: SharedCamera):
        super().__init__("ReturnToKitchen")
        self.link = link
        self.tagdet = tagdet
        self.cam = cam

    def update(self):
        set_status("going to the kitchen")
        frame = self.cam.get_frame()
        gray  = self.cam.get_gray()
        if gray is None or frame is None:
            return py_trees.common.Status.RUNNING

        dets = _detect_apriltags_any(self.tagdet, gray)
        _draw_tags(frame, dets)

        ids = [d["id"] for d in dets]
        if 0 in ids:
            self.link.send('SEEK_RIGHT_MARK')
            if wait_event(self.link, 'REACHED_RIGHT_MARK', 25):
                self.link.send('STOP')
                robot_state.update({
                    "at_base": True, "at_table": False,
                    "table_number": None, "food_loaded": False,
                    "tag_detected": None
                })
                global chef_ok_latched
                chef_ok_latched = False
                set_status("in kitchen ..ready for the next order")
                return py_trees.common.Status.SUCCESS

        return py_trees.common.Status.RUNNING
class Idle(py_trees.behaviour.Behaviour):
    def __init__(self, name="Idle"):
        super().__init__(name)
    def update(self):
        set_status("stopped ..ready for next order")
        return py_trees.common.Status.RUNNING

# ================== queue helpers (overlay) ==================
def _get_queue_snapshot(max_items: int = 5):
    """Return (count, list_of_first_items) safely."""
    with _orders_lock:
        q = robot_state.get("orders", None)
        if isinstance(q, deque):
            count = len(q)
            items = list(q)[:max_items]
            return count, items
        return 0, []

# ================== main ==================
def run_bt():
    # 1) load config
    cfg = yaml.safe_load(open('config.yaml', 'r'))

    serial_port = cfg.get('serial_port', '/dev/ttyACM0')
    baud        = cfg.get('baud', 115200)
    follow_sp   = cfg.get('follow_speed_percent', 55)

    cam_index   = cfg.get('vision', {}).get('camera_index', 0)
    cam_w       = cfg.get('vision', {}).get('frame_width', 424)
    cam_h       = cfg.get('vision', {}).get('frame_height', 240)
    cam_fps     = cfg.get('vision', {}).get('fps', None)

    # 2) init hardware
    link = SerialLink(serial_port, baud)
    cam  = SharedCamera(cam_index, cam_w, cam_h, cam_fps)

    # Tag detector: force to tag36h11 if possible
    try:
        tagdet = TagDetector(family="tag36h11")
    except TypeError:
        try:
            tagdet = TagDetector(families="tag36h11")
        except TypeError:
            tagdet = TagDetector()
            try:
                tagdet.set_family("tag36h11")
            except Exception:
                pass
    # camera preview window
    try:
        cv2.namedWindow("RobotCam", cv2.WINDOW_NORMAL)
        cv2.resizeWindow("RobotCam", 640, 480)
        cv2.moveWindow("RobotCam", 50, 50)
        print("[VISION] Preview window initialized")
    except Exception as e:
        print("[VISION] Preview window init failed:", e)

    # 3) start telegram bot in background
    try:
        from bot.telegram_bot_simple import start_bot_in_background
        # Ensure a deque exists for orders (if bot hasn't created it yet)
        with _orders_lock:
            if "orders" not in robot_state or not isinstance(robot_state["orders"], deque):
                robot_state["orders"] = deque()
        start_bot_in_background(robot_state, cfg['telegram']['token'])
    except Exception as e:
        print(f"[BOT] Warning: couldn't start telegram bot in background: {e}")

    # 4) build BT
    root = py_trees.composites.Selector(name="Root", memory=False)
    deliver = py_trees.composites.Sequence(name="Deliver", memory=True)

    deliver.add_children([
        DequeueNextOrder(),                    # pulls next FIFO order
        WaitForChefThumbsUp(cam),              # gesture gate
        FollowAndDetect(link, tagdet, cam, follow_sp),
        TagMatchesTable(link),
        DockAndWaitOK(link, cam),
        UndockAndResume(link, follow_sp),
        ReturnToKitchen(link, tagdet, cam)
    ])

    idle = Idle()
    root.add_children([deliver, idle])

    tree = py_trees.trees.BehaviourTree(root)
    print("[SYS] BT started. RobotCam window active.")

    # 5) loop
    try:
        while True:
            ok, frame = cam.read()
            if ok and frame is not None:
                # overlay status + last tag info + queue snapshot
                try:
                    status_txt = _current_status or ""
                    cv2.putText(frame, status_txt, (10, frame.shape[0]-20),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (50, 220, 50), 2)

                    tag_txt = f"Tags: {len(_last_ids)}  Last: {_last_ids[0] if _last_ids else '-'}"
                    cv2.putText(frame, tag_txt, (10, 30),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255,255,255), 2)

                    # queue overlay
                    q_count, q_items = _get_queue_snapshot(max_items=5)
                    q_tables = [str(it.get("table_number", "?")) for it in q_items]
                    current_tbl = robot_state.get("table_number")
                    cur_txt = f"Current: {current_tbl if current_tbl is not None else '-'}"
                    cv2.putText(frame, cur_txt, (10, 60),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255,255,0), 2)

                    q_txt = f"Queue({q_count}): [{', '.join(q_tables)}]"
                    cv2.putText(frame, q_txt, (10, 90),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0,255,255), 2)
                except Exception:
                    pass

                try:
                    cv2.imshow("RobotCam", frame)
                    cv2.waitKey(1)
                except Exception:
                    pass

            tree.tick()
            time.sleep(0.05)
    except KeyboardInterrupt:
        pass
    finally:
        try: link.send('STOP')
        except Exception: pass
        try: link.close()
        except Exception: pass
        cam.release()
        try: cv2.destroyAllWindows()
        except Exception: pass

if __name__ == '__main__':
    run_bt()