import cv2
import apriltag
import serial
import time

# ��� ������� �� ���������
arduino = serial.Serial('/dev/ttyACM0', 9600, timeout=1)
time.sleep(2)

# ����� ��������
cap = cv2.VideoCapture(15)

# AprilTag detector
options = apriltag.DetectorOptions(families="tag36h11")
detector = apriltag.Detector(options)

def send_cmd(cmd):
    arduino.write(cmd.encode())

while True:
    ret, frame = cap.read()
    if not ret:
        continue

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    detections = detector.detect(gray)

    for det in detections:
        tag_id = det.tag_id
        print("Detected:", tag_id)

        if tag_id == 2:  # �������
            print("��� �������")
            send_cmd('S')
            time.sleep(0.5)

            # �� ���� 90�
            send_cmd('R')
            time.sleep(1)   # ��� ���� ����� ��� ����� 90�
            send_cmd('S')

            # ����
            send_cmd('F')
            time.sleep(2)
            send_cmd('S')

            # ����� ������
            time.sleep(5)

            # ���� ����
            send_cmd('B')
            time.sleep(2)
            send_cmd('S')

        elif tag_id == 0:  # ������
            print("��� ������")
            send_cmd('S')
            time.sleep(1)

    cv2.imshow("Camera", frame)
    if cv2.waitKey(1) & 0xFF == 27:  # ESC ������
        break

cap.release()
cv2.destroyAllWindows()
arduino.close()
