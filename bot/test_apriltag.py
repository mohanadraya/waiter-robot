# ~/Desktop/myproject_ws/bot/test_apriltag.py
import cv2
from pupil_apriltags import Detector

FAMILY = "tag36h11"   # ������ ������ ��� tag25h9 �� tag16h5 �� ���
det = Detector(families=FAMILY, nthreads=2, quad_decimate=1.5, quad_sigma=1.0,
               refine_edges=True)

cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
print(f"[TEST] Family={FAMILY}  �  Press q to quit.")

while True:
    ok, frame = cap.read()
    if not ok:
        continue
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    res = det.detect(gray, estimate_tag_pose=False)

    for r in res:
        pts = r.corners.astype(int)
        for i in range(4):
            p1 = tuple(pts[i]); p2 = tuple(pts[(i+1)%4])
            cv2.line(frame, p1, p2, (0,255,0), 2)
        cv2.putText(frame, f"id:{r.tag_id}", tuple(pts[0]),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,0,255), 2)

    cv2.putText(frame, f"Tags:{len(res)}  Fam:{FAMILY}", (10,30),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (255,255,255), 2)
    cv2.imshow("ATest", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release(); cv2.destroyAllWindows()
