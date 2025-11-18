import serial

# ��� ��� ������ ��� ��� (����� /dev/ttyUSB0 �� /dev/ttyACM0)
ser = serial.Serial('/dev/ttyACM0', 9600)

print("���� 1 ������ LED �� 0 ������� (Ctrl+C ������):")

try:
    while True:
        data = input("> ")  # ���� �� ��������
        if data in ['0', '1']:
            ser.write(data.encode())  # ���� ���������
        else:
            print("����� ��� 0 �� 1")
except KeyboardInterrupt:
    print("\n�� ����� ��������")
    ser.close()
