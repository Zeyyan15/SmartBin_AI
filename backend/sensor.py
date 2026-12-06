
import threading
import time
from collections import deque

import serial


class ArduinoSensor:
    def __init__(self, port="COM11", baud_rate=115200):
        self.port = port
        self.baud_rate = baud_rate
        self.connection = None

        self.data = {
            "distance_cm": None,
            "distance_sensor_healthy": False,
            "bin_full": False,
            "proximity": "UNKNOWN",
            "lid_status": "UNKNOWN",
            "last_event": None
        }

        self._data_lock = threading.Lock()
        self._response_condition = threading.Condition()
        self._responses = deque(maxlen=200)
        self._reader_thread = None
        self._stop_event = threading.Event()
        self._write_lock = threading.Lock()

    def connect(self):
        if self.connection and self.connection.is_open:
            return True

        try:
            print(f"Connecting to Arduino on {self.port}...")

            self.connection = serial.Serial(
                port=self.port,
                baudrate=self.baud_rate,
                timeout=0.1,
                write_timeout=2
            )

            # Opening the serial port may reset the Arduino.
            time.sleep(2)
            self.connection.reset_input_buffer()

            self._stop_event.clear()
            self._reader_thread = threading.Thread(
                target=self._reader_loop,
                name="ArduinoSerialReader",
                daemon=True
            )
            self._reader_thread.start()

            print("Arduino connected successfully.")
            return True

        except (serial.SerialException, OSError) as error:
            print("Arduino connection failed:", error)
            self.connection = None
            return False

    def parse_line(self, line):
        line = line.strip()
        if not line:
            return

        with self._data_lock:
            if line.startswith("DISTANCE:"):
                value = line.split(":", 1)[1]

                if value == "OUT_OF_RANGE":
                    self.data["distance_cm"] = None
                    self.data["distance_sensor_healthy"] = False
                else:
                    try:
                        self.data["distance_cm"] = float(value)
                        self.data["distance_sensor_healthy"] = True
                    except ValueError:
                        pass

            elif line == "IR:FULL":
                self.data["bin_full"] = True

            elif line == "IR:NOT_FULL":
                self.data["bin_full"] = False

            elif line.startswith("PROXIMITY:"):
                self.data["proximity"] = line.split(":", 1)[1]

            elif line == "STATUS:OPEN":
                self.data["lid_status"] = "OPEN"

            elif line == "STATUS:CLOSED":
                self.data["lid_status"] = "CLOSED"

            elif line.startswith("EVENT:"):
                self.data["last_event"] = line.split(":", 1)[1]

            elif line == "SENSOR:OK":
                self.data["distance_sensor_healthy"] = True

            elif line == "SENSOR:ERROR":
                self.data["distance_sensor_healthy"] = False

        # Keep a copy of every received line for command-response matching.
        with self._response_condition:
            self._responses.append(line)
            self._response_condition.notify_all()

    def _reader_loop(self):
        while not self._stop_event.is_set():
            connection = self.connection

            if connection is None or not connection.is_open:
                break

            try:
                raw_line = connection.readline()

                if raw_line:
                    line = raw_line.decode(
                        "utf-8",
                        errors="replace"
                    ).strip()

                    if line:
                        self.parse_line(line)

            except (serial.SerialException, OSError) as error:
                if not self._stop_event.is_set():
                    print("Arduino reader error:", error)
                break

    def get_latest_data(self):
        with self._data_lock:
            return self.data.copy()

    def read_sensor_data(self):
        # Compatibility with existing code.
        # The dedicated reader thread owns serial input.
        return self.get_latest_data()

    def send_and_wait(
        self,
        command,
        expected_response,
        timeout=5,
        failure_prefixes=("ERROR:", "STATUS:BLOCKED")
    ):
        connection = self.connection

        if connection is None or not connection.is_open:
            print("Arduino is not connected.")
            return False

        # Prevent simultaneous commands from being sent.
        with self._write_lock:
            with self._response_condition:
                self._responses.clear()

            try:
                connection.write((command + "\n").encode("utf-8"))
                connection.flush()
            except (serial.SerialException, OSError) as error:
                print("Arduino write error:", error)
                return False

            deadline = time.monotonic() + timeout

            while time.monotonic() < deadline:
                with self._response_condition:
                    remaining = deadline - time.monotonic()

                    if not self._responses:
                        self._response_condition.wait(
                            timeout=max(0, remaining)
                        )

                    responses = list(self._responses)
                    self._responses.clear()

                for line in responses:
                    print("Arduino:", line)

                    if line == expected_response:
                        return True

                    if any(
                        line.startswith(prefix)
                        for prefix in failure_prefixes
                    ):
                        return False

            print(f"Timed out waiting for: {expected_response}")
            return False

    def close(self):
        self._stop_event.set()

        connection = self.connection

        if connection is not None:
            try:
                if connection.is_open:
                    connection.close()
            except (serial.SerialException, OSError):
                pass

        if (
            self._reader_thread is not None
            and self._reader_thread.is_alive()
            and threading.current_thread() != self._reader_thread
        ):
            self._reader_thread.join(timeout=1.5)

        self.connection = None
        self._reader_thread = None
        print("Arduino connection closed.")
