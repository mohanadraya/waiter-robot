import cv2
import math
try:
    import mediapipe as mp
    MP_AVAILABLE = True
except Exception:
    MP_AVAILABLE = False

class Gesture:
    NONE = 0
    THUMBS_UP = 1  # ??
    OK_SIGN = 2    # ??

def _is_thumb_up(landmarks):
    wrist = landmarks[0]
    tips = [landmarks[i] for i in [4,8,12,16,20]]
    return tips[0].y < min(tips[1].y, tips[2].y) and tips[3].y < tips[4].y

def _is_ok_sign(landmarks):
    t = landmarks[4]
    i = landmarks[8]
    d = math.hypot(t.x - i.x, t.y - i.y)
    return d < 0.05

class GestureDetector:
    def __init__(self):
        if not MP_AVAILABLE:
            raise RuntimeError("MediaPipe not available")
        self.mp_hands = mp.solutions.hands
        self.hands = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=1,
            min_detection_confidence=0.6,
            min_tracking_confidence=0.5
        )

    def detect(self, frame_bgr):
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        res = self.hands.process(rgb)
        if not res.multi_hand_landmarks:
            return Gesture.NONE
        lm = res.multi_hand_landmarks[0].landmark
        if _is_ok_sign(lm):
            return Gesture.OK_SIGN
        if _is_thumb_up(lm):
            return Gesture.THUMBS_UP
        return Gesture.NONE
