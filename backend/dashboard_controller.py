
import cv2
import time
import queue
import threading
import sqlite3

from pathlib import Path

from backend.camera import SmartBinCamera
from backend.database import SmartBinDatabase


class DashboardSmartBinController(SmartBinCamera):

    def __init__(self, camera_index=0, arduino_port="COM11"):
        super().__init__(
            camera_index=camera_index,
            arduino_port=arduino_port,
        )

        self.database = SmartBinDatabase()

        self.previous_proximity = "UNKNOWN"

        self.running = False
        self.initialized = False

        self.latest_sensor_data = None
        self.latest_frame = None
        self.last_error = None

        self._worker_thread = None
        self._stop_event = threading.Event()
        self._ready_event = threading.Event()

        self._state_lock = threading.Lock()
        self._command_queue = queue.Queue()

        # Voice assistant state.
        self.voice_assistant = None
        self.voice_start_thread = None
        self.voice_running = False
        self.voice_starting = False

        self._voice_result = {
            "recognized_text": "",
            "command": "",
            "response": "Voice assistant is stopped.",
            "similarity": None,
            "matched_phrase": "",
            "match_type": "",
            "scores": {},
            "threshold": None,
            "margin": None,
            "updated_at": time.time()
        }

        self._command_result = {
            "message": "No command submitted.",
            "success": None,
            "updated_at": time.time()
        }

    # --------------------------------------------------
    # INITIALIZATION
    # --------------------------------------------------

    def initialize(self):
        if self._worker_thread and self._worker_thread.is_alive():
            return True

        self._stop_event.clear()
        self._ready_event.clear()
        self._stopped = False
        self.last_error = None

        self._worker_thread = threading.Thread(
            target=self._worker_loop,
            name="SmartBinDashboardWorker",
            daemon=True
        )

        self._worker_thread.start()

        if not self._ready_event.wait(timeout=20):
            self.last_error = "System initialization timed out."
            self.shutdown()
            return False

        return self.initialized

    def _initialize_hardware(self):
        if not self.arduino.connect():
            raise RuntimeError("Unable to connect to Arduino.")

        self.servo = self._create_servo_controller()

        if not self.servo.get_status():
            print("Warning: Could not synchronize Arduino status.")

        self.camera = cv2.VideoCapture(self.camera_index)

        if not self.camera.isOpened():
            raise RuntimeError("Unable to access webcam.")

        self.camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

        # YOLO is started separately and is used only for
        # frontend visual object detection.
        self.start_yolo_worker()

        self.running = True
        self.initialized = True

        print("SmartBin dashboard worker initialized.")

    def _create_servo_controller(self):
        from backend.servo_controller import ServoController
        return ServoController(self.arduino)

    # --------------------------------------------------
    # VOICE ASSISTANT
    # --------------------------------------------------

    def start_voice_assistant(self):
        if not self.running:
            return False

        if self.voice_running or self.voice_starting:
            return False

        self.voice_starting = True

        self.voice_start_thread = threading.Thread(
            target=self._start_voice_worker,
            name="SmartBinVoiceStarter",
            daemon=True
        )

        self.voice_start_thread.start()
        return True

    def _start_voice_worker(self):
        try:
            from backend.voice_assistant import VoiceAssistant

            assistant = VoiceAssistant(
                on_command=self._receive_voice_command
            )

            self.voice_assistant = assistant
            assistant.start()

            self.voice_running = assistant.running

            with self._state_lock:
                self._voice_result = {
                    "recognized_text": "",
                    "command": "",
                    "response": (
                        "Voice assistant is listening."
                        if self.voice_running
                        else "Voice assistant could not start."
                    ),
                    "updated_at": time.time()
                }

        except Exception as error:
            print("Voice assistant startup error:", error)

            with self._state_lock:
                self._voice_result = {
                    "recognized_text": "",
                    "command": "",
                    "response": f"Voice assistant error: {error}",
                    "updated_at": time.time()
                }

        finally:
            self.voice_starting = False

    def _receive_voice_command(self, result):
        """
        Called by the ASR thread.

        It only queues the command. It never operates
        the Arduino or servo directly.
        """

        if not self.running or self._stop_event.is_set():
            return

        self._command_queue.put(("VOICE", result))

    def stop_voice_assistant(self):
        assistant = self.voice_assistant

        if assistant is not None:
            assistant.stop()

        self.voice_assistant = None
        self.voice_running = False
        self.voice_starting = False

        with self._state_lock:
            self._voice_result = {
                "recognized_text": "",
                "command": "",
                "response": "Voice assistant is stopped.",
                "updated_at": time.time()
            }

    # --------------------------------------------------
    # STATE MANAGEMENT
    # --------------------------------------------------

    def _publish_state(self, frame=None, sensor_data=None):
        with self._state_lock:

            # Camera frames are displayed locally through OpenCV.
            # Do not copy or stream frames to Streamlit.
            if sensor_data is not None:
                self.latest_sensor_data = sensor_data.copy()

            self._snapshot = {
                "prediction": (
                    self.last_prediction.copy()
                    if self.last_prediction else None
                ),

                # YOLO is visual-only and does not affect decisions.
                "yolo_detections": self.get_yolo_detections(),
                "yolo_error": self.yolo_error,

                "decision": self.last_decision.copy(),

                "lid_status": self.arduino.get_latest_data().get(
                    "lid_status", "UNKNOWN"
                ),

                "interaction_locked": (
                    self.interaction_latched
                    or self.interaction_recorded
                ),

                "running": self.running,
                "error": self.last_error,

                "command_result": self._command_result.copy(),
                "voice_result": self._voice_result.copy(),

                "voice_running": self.voice_running,
                "voice_starting": self.voice_starting
            }

    # --------------------------------------------------
    # COMMAND PROCESSING
    # --------------------------------------------------

    def _process_commands(self):
        while True:
            try:
                queued_item = self._command_queue.get_nowait()
            except queue.Empty:
                break

            try:
                if (
                    isinstance(queued_item, tuple)
                    and queued_item[0] == "VOICE"
                ):
                    self._process_voice_command(queued_item[1])

                else:
                    self._process_hardware_command(queued_item)

            except Exception as error:
                print("Command processing error:", error)

                with self._state_lock:
                    self._command_result = {
                        "message": f"Command failed: {error}",
                        "success": False,
                        "updated_at": time.time()
                    }

            finally:
                self._command_queue.task_done()

    def _process_hardware_command(self, command):
        success = False

        if command == "OPEN":
            if self.servo is not None:
                success = self.servo.open_lid()

                if success:
                    self.interaction_latched = True
                    self.interaction_recorded = True
                    self.proximity_clear_since = None

            message = (
                "Manual open command completed."
                if success
                else (
                    "Unable to open lid. Check bin and sensor "
                    "safety conditions."
                )
            )

        elif command == "CLOSE":
            if self.servo is not None:
                success = self.servo.close_lid()

            message = (
                "Manual close command completed."
                if success
                else (
                    "Unable to close lid. The area may not be clear "
                    "or the sensor may be unhealthy."
                )
            )

        else:
            message = "Unknown command."

        with self._state_lock:
            self._command_result = {
                "message": message,
                "success": success,
                "updated_at": time.time()
            }

    def _process_voice_command(self, result):

        command = result.get("command", "UNKNOWN")
        recognized_text = result.get("recognized_text", "")

        print("\nProcessing voice command:", command)

        success = False
        response = result.get("response", "")

        if command in ("OPEN", "CLOSE"):

            self._process_hardware_command(command)

            with self._state_lock:
                success = self._command_result["success"]
                response = self._command_result["message"]

        elif command == "STATUS":

            sensor_data = self.arduino.get_latest_data()

            distance = sensor_data.get("distance_cm")
            bin_full = sensor_data.get("bin_full", False)
            lid_status = sensor_data.get("lid_status", "UNKNOWN")

            bin_status = "FULL" if bin_full else "AVAILABLE"

            response = (
                f"The bin is {bin_status}. "
                f"The lid is {lid_status.lower()}."
            )

            if distance is not None:
                response += (
                    f" Distance reading is {distance} centimeters."
                )

            success = True

        elif command == "IDENTIFY":

            prediction = self.last_prediction

            if prediction:
                waste = prediction.get("class", "unknown")

                confidence = (
                    self.get_classification_confidence_percentage()
                )

                if confidence is not None:
                    response = (
                        f"The detected waste is {waste}, "
                        f"with {confidence:.1f} percent confidence."
                    )
                else:
                    response = (
                        f"The detected waste is {waste}, "
                        "but its confidence is unavailable."
                    )

                success = True

            else:
                response = "No waste prediction is available yet."

        elif command == "LAST_WASTE":

            response = self._get_last_waste()
            success = True

        else:

            response = "Sorry, I could not understand that command."

        # Save voice command and semantic matching information.
        try:
            self.database.log_voice_command(
                recognized_text=recognized_text,
                detected_command=command,
                similarity=result.get("similarity"),
                matched_phrase=result.get("matched_phrase"),
                match_type=result.get("match_type"),
                threshold=result.get("threshold"),
                margin=result.get("margin"),
                command_accepted=(command != "UNKNOWN")
            )

        except Exception as error:
            print("Voice command logging error:", error)

        # Preserve semantic matching information for dashboard.
        with self._state_lock:

            self._voice_result = {
                "recognized_text": recognized_text,
                "command": command,
                "response": response,

                "similarity": result.get("similarity"),
                "matched_phrase": result.get("matched_phrase", ""),
                "match_type": result.get("match_type", ""),
                "scores": result.get("scores", {}),
                "threshold": result.get("threshold"),
                "margin": result.get("margin"),

                "updated_at": time.time()
            }

            self._command_result = {
                "message": response,
                "success": success,
                "updated_at": time.time()
            }

        print("Voice assistant response:", response)

        if result.get("similarity") is not None:
            print(
                "Command similarity:",
                f"{result['similarity']:.4f}"
            )

        print("Match type:", result.get("match_type", "UNKNOWN"))

    def _get_last_waste(self):
        """Retrieve the latest logged waste classification."""

        database_path = (
            Path(__file__).resolve().parent.parent
            / "data"
            / "smartbin.db"
        )

        try:
            with sqlite3.connect(database_path) as connection:
                cursor = connection.cursor()

                cursor.execute("""
                    SELECT waste_class, confidence, timestamp
                    FROM events
                    WHERE waste_class IS NOT NULL
                    ORDER BY id DESC
                    LIMIT 1
                """)

                row = cursor.fetchone()

            if row is None:
                return "There are no previous waste detection records."

            waste_class, confidence, timestamp = row

            return (
                f"The last detected waste was {waste_class}, "
                f"with {confidence * 100:.1f} percent confidence. "
                f"It was recorded at {timestamp}."
            )

        except Exception as error:
            print("Database retrieval error:", error)
            return "I could not retrieve the last waste detection."

    # --------------------------------------------------
    # MAIN BACKGROUND WORKER
    # --------------------------------------------------

    def _worker_loop(self):
        try:
            self._initialize_hardware()

            # Open a local OpenCV window.
            cv2.namedWindow(
                "SmartBin AI - Integrated System",
                cv2.WINDOW_NORMAL
            )

            self._publish_state()
            self._ready_event.set()

            while not self._stop_event.is_set():

                self._process_commands()

                ret, frame = self.camera.read()

                if not ret:
                    raise RuntimeError("Unable to read webcam frame.")

                sensor_data = self.arduino.get_latest_data()

                # MobileNetV2 classification runs continuously.
                # The decision engine uses proximity and sensor
                # conditions only to determine interaction eligibility.
                display_frame, self.previous_proximity = (
                    self.process_frame(
                        frame,
                        sensor_data,
                        self.previous_proximity
                    )
                )

                # Display camera locally instead of streaming
                # frames to the Streamlit browser.
                cv2.imshow(
                    "SmartBin AI - Integrated System",
                    display_frame
                )

                key = cv2.waitKey(1) & 0xFF

                if key == ord("q"):
                    print("\nQ pressed. Stopping SmartBin...")
                    self._stop_event.set()
                    break

                # Publish system information without camera frames.
                self._publish_state(
                    sensor_data=self.arduino.get_latest_data()
                )

                time.sleep(0.01)

        except Exception as error:
            self.last_error = str(error)
            print("Dashboard worker error:", error)

        finally:
            self.stop_voice_assistant()

            self.running = False
            self.initialized = False

            # Stop YOLO, release camera and close OpenCV windows.
            super().stop()

            self._publish_state()
            self._ready_event.set()

    # --------------------------------------------------
    # DASHBOARD INTERFACE
    # --------------------------------------------------

    def get_snapshot(self):
        with self._state_lock:
            snapshot = getattr(self, "_snapshot", {}).copy()

            sensor_data = (
                self.latest_sensor_data.copy()
                if self.latest_sensor_data is not None
                else None
            )

        # No camera frame is returned to Streamlit.
        snapshot["frame"] = None
        snapshot["sensor_data"] = sensor_data

        return snapshot

    def _submit_command(self, command):
        if not self.running or self._stop_event.is_set():
            return False

        self._command_queue.put(command)
        return True

    def manual_open(self):
        return self._submit_command("OPEN")

    def manual_close(self):
        return self._submit_command("CLOSE")

    def shutdown(self):
        self._stop_event.set()
        self.stop_voice_assistant()

        if (
            self._worker_thread is not None
            and self._worker_thread.is_alive()
            and threading.current_thread() != self._worker_thread
        ):
            self._worker_thread.join(timeout=5)

        self.running = False
        self.initialized = False

    def stop(self):
        self.shutdown()
