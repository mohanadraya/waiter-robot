import threading, queue, serial, time

class SerialLink:
    def __init__(self, port, baud=115200):
        self.port = port
        self.baud = baud
        self.ser = serial.Serial(port, baud, timeout=0.02)
        self.rx = queue.Queue()
        self.alive = True
        self.t = threading.Thread(target=self._reader, daemon=True)
        self.t.start()

    def _reader(self):
        buf = b""
        while self.alive:
            try:
                data = self.ser.read(64)
                if data:
                    buf += data
                    while b"\n" in buf:
                        line, buf = buf.split(b"\n", 1)
                        line = line.decode(errors='ignore').strip()
                        if line:
                            self.rx.put(line)
                else:
                    time.sleep(0.01)
            except Exception:
                time.sleep(0.1)

    def send(self, *parts):
        msg = ",".join(str(p) for p in ("CMD",)+parts) + "\n"
        self.ser.write(msg.encode())

    def get_event(self, timeout=None):
        try:
            line = self.rx.get(timeout=timeout)
        except queue.Empty:
            return None, None
        if line.startswith("EV,"):
            bits = line.split(',')
            name = bits[1] if len(bits) > 1 else ""
            val = int(bits[2]) if len(bits) > 2 and bits[2].isdigit() else None
            return name, val
        return None, None

    def close(self):
        self.alive = False
        try:
            self.ser.close()
        except Exception:
            pass
