import cv2
import math
import time

# MediaPipe
import mediapipe as mp
mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils
mp_styles = mp.solutions.drawing_styles

# ���� ������
def dist(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])

def finger_is_folded(landmarks, tip_idx, pip_idx):
    """
    ���� ���� ��� ���� ��� ������ (tip) ���� ��� �����/���� ���� �� ������ PIP.
    ��� �� ���������� ������� [0..1]� ����� ������� Y (�� ������ �������� ��� ������)
    ������: �� OpenCV ���� Y ���� ������ ��� ������ ����� ����� ���� ���� ������.
    """
    tip = landmarks[tip_idx]
    pip = landmarks[pip_idx]
    # ���� ��� ���� ���� = tip ���� ������ �� ��� ����� ���� (������ ������� ����� ����)
    return dist(tip, landmarks[0]) < dist(pip, landmarks[0])

def classify_gesture(landmarks):
    """
    landmarks: ����� ���� 21 �� ���� (x,y) ������� [0..1]
    ����: "OK" �� "THUMBS_UP" �� "OTHER"
    """

    # ������ ����� Mediapipe
    WRIST = 0
    THUMB_TIP, THUMB_IP, THUMB_MCP = 4, 3, 2
    INDEX_TIP, INDEX_PIP = 8, 6
    MIDDLE_TIP, MIDDLE_PIP = 12, 10
    RING_TIP, RING_PIP = 16, 14
    PINKY_TIP, PINKY_PIP = 20, 18

    # ���� �����
    thumb_tip = landmarks[THUMB_TIP]
    index_tip = landmarks[INDEX_TIP]
    wrist = landmarks[WRIST]

    # ����� "��� ����" ���� ����� ����� (������� �� ����� ���� �������)
    hand_scale = dist(wrist, index_tip) + 1e-6

    # ��� OK: ����� ��� ��� ��� ������� ���� �������
    thumb_index_dist = dist(thumb_tip, index_tip)
    ok_close = thumb_index_dist < 0.28 * hand_scale
    middle_folded = finger_is_folded(landmarks, MIDDLE_TIP, MIDDLE_PIP)
    ring_folded   = finger_is_folded(landmarks, RING_TIP,   RING_PIP)
    pinky_folded  = finger_is_folded(landmarks, PINKY_TIP,  PINKY_PIP)

    # ��� ������� �������� ������ ����ɡ ������ ��� ����� �� (����/����/����) ��� ������ ����
    not_too_folded_count = sum([not middle_folded, not ring_folded, not pinky_folded])
    if ok_close and not_too_folded_count >= 1:
        return "OK"

    # ��� Thumbs Up:
    # 1) ������� ���� ������ �� ���� ����
    # 2) ���� ������� ����� ������
    # 3) ����� ������� "������" ���� ����� ���� (������� ���� �� ����� ��� ����ɡ ��� ���� ����� �������)
    # ������ �������: ��� ������� ���� �� IP �MCP �� �����
    thumb_extended = (dist(thumb_tip, wrist) > dist(landmarks[THUMB_IP], wrist)
                      and dist(thumb_tip, wrist) > dist(landmarks[THUMB_MCP], wrist))

    other_folded = (
        finger_is_folded(landmarks, INDEX_TIP, INDEX_PIP) and
        finger_is_folded(landmarks, MIDDLE_TIP, MIDDLE_PIP) and
        finger_is_folded(landmarks, RING_TIP,   RING_PIP) and
        finger_is_folded(landmarks, PINKY_TIP,  PINKY_PIP)
    )

    # ����� "����� �������": ���� �� MCP ��� TIP
    v_thumb = (thumb_tip[0] - landmarks[THUMB_MCP][0],
               thumb_tip[1] - landmarks[THUMB_MCP][1])
    # ���� "����" ����: �� ����� ��� ��� ���� (�������� ���� ������� ����� �������)
    palm_up = (landmarks[9][0] - wrist[0], landmarks[9][1] - wrist[1])

    # ����� ��� �������� (������� �������)
    def angle(u, v):
        ux, uy = u
        vx, vy = v
        dot = ux*vx + uy*vy
        nu = math.hypot(ux, uy) + 1e-6
        nv = math.hypot(vx, vy) + 1e-6
        cosang = max(-1.0, min(1.0, dot/(nu*nv)))
        return math.degrees(math.acos(cosang))

    # ��� ��� ������� ������ ������� ���� ����� "����" ������ (�� ���� �� ����� ����� ������ ��� ������)
    # ��� �� ���� Y ����� ����� ������� "������" ����� ����� v_thumb �� y ���� ���� ����
    thumb_up_direction = (v_thumb[1] < -0.05)  # ���� ����� ������

    if thumb_extended and other_folded and thumb_up_direction:
        return "THUMBS_UP"

    return "OTHER"

def main():
    cap = cv2.VideoCapture(0)
    # ���� ����ѡ ���� ����� ����� ��� ��� �����:
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    # ���� ������ ������ �� ���� ����� ����
    MIRROR = True

    last_label = "�"
    last_change_t = time.time()

    with mp_hands.Hands(
        model_complexity=0,       # ���� ��� ���������
        max_num_hands=1,
        min_detection_confidence=0.6,
        min_tracking_confidence=0.6
    ) as hands:

        while True:
            ret, frame = cap.read()
            if not ret:
                print("�� ��� ������ ���� �� ��������.")
                break

            if MIRROR:
                frame = cv2.flip(frame, 1)

            # BGR -> RGB
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            result = hands.process(rgb)

            label = "No Hand"
            if result.multi_hand_landmarks:
                hand_landmarks = result.multi_hand_landmarks[0]

                # ������� �������� ������ (������ ����� 2D ��� ��� ����� ������)
                h, w = frame.shape[:2]
                pts = []
                for lm in hand_landmarks.landmark:
                    x = lm.x
                    y = lm.y
                    pts.append((x, y))  # ����� ��� ����� ������� [0..1]

                label = classify_gesture(pts)

                # ��� ����
                mp_draw.draw_landmarks(
                    frame,
                    hand_landmarks,
                    mp_hands.HAND_CONNECTIONS,
                    mp_styles.get_default_hand_landmarks_style(),
                    mp_styles.get_default_hand_connections_style()
                )

            # ���� ���� (�� ����� �� ���� ��� ��� ���� �������)
            if label != last_label:
                last_label = label
                last_change_t = time.time()

            # ��� �������
            cv2.rectangle(frame, (10, 10), (260, 70), (0, 0, 0), -1)
            cv2.putText(frame, f'Gesture: {last_label}',
                        (20, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)

            cv2.imshow("Hand Gesture (OK / ThumbsUp) - q to quit", frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()