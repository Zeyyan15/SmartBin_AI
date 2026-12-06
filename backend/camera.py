
import cv2
import time
import threading

from pathlib import Path

from backend.model import WasteClassifier
from backend.sensor import ArduinoSensor
from backend.servo_controller import ServoController
from backend.decision_engine import DecisionEngine
from backend.database import SmartBinDatabase


class SmartBinCamera:

    # These are COCO object labels used only by YOLO's visual detection.
    # They are not waste material classifications.
    YOLO_CLASS_MAPPING = {
        "bottle": "Bottle",
        "wine glass": "Wine Glass",
        "book": "Book"
    }

    def __init__(self, camera_index=0, arduino_port="COM11"):
        self.camera_index = camera_index
        self.arduino_port = arduino_port

        # MobileNetV2 remains the only operational waste classifier.
        self.classifier = WasteClassifier()

        self.arduino = ArduinoSensor(port=self.arduino_port)

        self.decision_engine = DecisionEngine(
            confidence_threshold=0.70
        )

        self.database = SmartBinDatabase()

        self.servo = None
        self.camera = None

        # MobileNetV2 prediction state.
        # Classification runs periodically regardless of proximity.
        self.last_prediction = None
        self.last_prediction_time = 0
        self.prediction_interval = 1.0

        # YOLO visual detection state.
        self.yolo_model = None
        self.last_yolo_detections = []
        self.yolo_error = None

        self.yolo_interval = 0.8
        self.yolo_image_size = 416
        self.yolo_confidence = 0.35

        self._yolo_frame = None
        self._yolo_lock = threading.Lock()
        self._yolo_stop_event = threading.Event()
        self._yolo_thread = None

        # Prevent repeated interactions for the same item.
        self.interaction_latched = False
        self.interaction_recorded = False
        self.proximity_clear_since = None
        self.rearm_clear_seconds = 2.0

        self.last_decision = {
            "decision": "INITIALIZING",
            "accepted": False,
            "should_open": False,
            "reason": "Initializing SmartBin AI."
        }

        self._stopped = False

    # --------------------------------------------------
    # SYSTEM STARTUP
    # --------------------------------------------------

    def start(self):
        print("\n====================================")
        print("       SMARTBIN AI SYSTEM")
        print("====================================")

        if not self.arduino.connect():
            raise RuntimeError("Unable to connect to Arduino.")

        self.servo = ServoController(self.arduino)
        self.servo.get_status()

        self.camera = cv2.VideoCapture(self.camera_index)

        if not self.camera.isOpened():
            self.stop()
            raise RuntimeError(
                "Unable to access webcam. Check camera permissions."
            )

        self.camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

        self.start_yolo_worker()

        print("\nSmartBin AI started successfully!")
        print("MobileNetV2 continuous waste classification is enabled.")
        print("YOLO11n filtered visual detection is enabled.")
        print(
            "YOLO display classes:",
            list(self.YOLO_CLASS_MAPPING.values())
        )
        print("Automatic interaction requires 70% confidence.")
        print("Database logging is enabled for successful interactions.")
        print("Press Q to quit.")

        self.run()

    # --------------------------------------------------
    # YOLO BACKGROUND WORKER
    # --------------------------------------------------

    def start_yolo_worker(self):
        if (
            self._yolo_thread is not None
            and self._yolo_thread.is_alive()
        ):
            return

        self._yolo_stop_event.clear()
        self.yolo_error = None

        self._yolo_thread = threading.Thread(
            target=self._yolo_worker,
            name="SmartBinYOLOWorker",
            daemon=True
        )

        self._yolo_thread.start()

    def _yolo_worker(self):
        try:
            from ultralytics import YOLO

            project_root = Path(__file__).resolve().parent.parent
            local_model = project_root / "yolo11n.pt"

            model_path = (
                str(local_model)
                if local_model.exists()
                else "yolo11n.pt"
            )

            print("\nLoading pretrained YOLO11n model...")

            self.yolo_model = YOLO(model_path)

            print("YOLO11n loaded successfully (CPU mode).")

        except Exception as error:
            self.yolo_error = str(error)
            print("YOLO initialization error:", error)
            return

        while not self._yolo_stop_event.is_set():

            frame = None

            with self._yolo_lock:
                if self._yolo_frame is not None:
                    frame = self._yolo_frame.copy()

            if frame is None:
                self._yolo_stop_event.wait(0.1)
                continue

            try:
                results = self.yolo_model.predict(
                    source=frame,
                    imgsz=self.yolo_image_size,
                    conf=self.yolo_confidence,
                    iou=0.45,
                    device="cpu",
                    verbose=False
                )

                detections = []

                if results and results[0].boxes is not None:
                    result = results[0]
                    names = result.names

                    for box in result.boxes:

                        class_id = int(box.cls[0].item())
                        original_class = names[class_id]

                        # Display only the selected COCO classes.
                        if original_class not in self.YOLO_CLASS_MAPPING:
                            continue

                        coordinates = (
                            box.xyxy[0]
                            .cpu()
                            .tolist()
                        )

                        confidence = float(box.conf[0].item())

                        detections.append({
                            "class": self.YOLO_CLASS_MAPPING[
                                original_class
                            ],
                            "coco_class": original_class,
                            "confidence": confidence,
                            "confidence_percentage": confidence * 100,
                            "box": [
                                int(value)
                                for value in coordinates
                            ]
                        })

                with self._yolo_lock:
                    self.last_yolo_detections = detections
                    self.yolo_error = None

            except Exception as error:
                self.yolo_error = str(error)
                print("YOLO detection error:", error)

            self._yolo_stop_event.wait(self.yolo_interval)

    def update_yolo_frame(self, frame):
        """Store only the newest frame for YOLO inference."""
        with self._yolo_lock:
            self._yolo_frame = frame.copy()

    def get_yolo_detections(self):
        with self._yolo_lock:
            return [
                detection.copy()
                for detection in self.last_yolo_detections
            ]

    # --------------------------------------------------
    # MOBILENETV2 CONFIDENCE FORMATTING
    # --------------------------------------------------

    def get_classification_confidence_percentage(self):
        """Return MobileNetV2 confidence as a percentage."""

        if not self.last_prediction:
            return None

        confidence_percentage = self.last_prediction.get(
            "confidence_percentage"
        )

        if confidence_percentage is not None:
            try:
                return float(confidence_percentage)
            except (TypeError, ValueError):
                pass

        confidence = self.last_prediction.get("confidence")

        if confidence is None:
            return None

        try:
            confidence = float(confidence)
        except (TypeError, ValueError):
            return None

        if 0.0 <= confidence <= 1.0:
            return confidence * 100

        return confidence

    # --------------------------------------------------
    # MOBILENETV2 WASTE CLASSIFICATION
    # --------------------------------------------------

    def perform_prediction(self, frame):
        """
        Run MobileNetV2 independently of ultrasonic proximity.

        A new prediction is attempted approximately every second.
        """

        try:
            prediction = self.classifier.predict(frame)

            # Update the prediction timestamp even if no prediction
            # is returned, so the model is not called every frame.
            self.last_prediction_time = time.time()

            if not prediction:
                self.last_prediction = None
                return

            self.last_prediction = prediction

            confidence_percentage = (
                self.get_classification_confidence_percentage()
            )

            print("\nMobileNetV2 Waste Classification:")
            print("Waste:", prediction.get("class"))
            print(
                "Confidence:",
                (
                    f"{confidence_percentage:.2f}%"
                    if confidence_percentage is not None
                    else "Unavailable"
                )
            )

        except Exception as error:
            print("AI prediction error:", error)

            # Do not allow an old high-confidence prediction
            # to trigger an interaction after a prediction failure.
            self.last_prediction = None
            self.last_prediction_time = time.time()

    # --------------------------------------------------
    # DATABASE LOGGING
    # --------------------------------------------------

    def log_interaction(self, sensor_data, decision):
        """
        Store a qualifying interaction.

        This method is called only after the decision engine accepts
        the item and the servo successfully opens the lid.
        """

        prediction = self.last_prediction or {}

        confidence = prediction.get("confidence")

        if confidence is None:
            confidence_percentage = (
                self.get_classification_confidence_percentage()
            )

            if confidence_percentage is not None:
                confidence = confidence_percentage / 100

        if confidence is not None:
            try:
                confidence = float(confidence)
            except (TypeError, ValueError):
                confidence = None

        event_id = self.database.log_event(
            waste_class=prediction.get("class"),
            confidence=confidence,
            distance_cm=sensor_data.get("distance_cm"),
            proximity=sensor_data.get("proximity"),
            bin_full=sensor_data.get("bin_full", False),
            decision=decision.get("decision", "UNKNOWN"),
            reason=decision.get("reason"),
            lid_status=self.arduino.get_latest_data().get(
                "lid_status", "UNKNOWN"
            )
        )

        print(f"Interaction saved. Event ID: {event_id}")
        return event_id

    # --------------------------------------------------
    # INTERACTION LOCK
    # --------------------------------------------------

    def update_interaction_lock(self, sensor_data):
        """
        Rearm the system after:
        1. The object leaves the proximity area.
        2. The lid is closed.
        3. The area remains clear for two seconds.

        The latest MobileNetV2 prediction is deliberately retained.
        """

        current_time = time.monotonic()

        proximity = sensor_data.get("proximity", "UNKNOWN")
        lid_status = sensor_data.get("lid_status", "UNKNOWN")

        if proximity == "CLEAR":
            if self.proximity_clear_since is None:
                self.proximity_clear_since = current_time
        else:
            self.proximity_clear_since = None

        if (
            (self.interaction_latched or self.interaction_recorded)
            and lid_status == "CLOSED"
            and self.proximity_clear_since is not None
            and current_time - self.proximity_clear_since
            >= self.rearm_clear_seconds
        ):
            self.interaction_latched = False
            self.interaction_recorded = False

            # Do not clear last_prediction.
            # Classification must remain visible continuously.

            print("\nNew interaction is now allowed.")

    # --------------------------------------------------
    # DECISION ENGINE AND SERVO CONTROL
    # --------------------------------------------------

    def process_interaction(self, sensor_data):
        """
        Evaluate the current prediction and sensor readings.

        An interaction is recorded only when:
        - The ultrasonic sensor is healthy.
        - The bin is not full.
        - Proximity is DETECTED.
        - MobileNetV2 confidence is at least 70%.
        - The waste class is valid.
        - The servo successfully opens the lid.

        Low-confidence predictions do not lock the interaction.
        """

        self.last_decision = self.decision_engine.evaluate(
            sensor_data,
            self.last_prediction
        )

        # Do not process another interaction while the current
        # item is already being handled.
        if self.interaction_recorded or self.interaction_latched:
            return

        # The ultrasonic sensor determines interaction eligibility.
        if sensor_data.get("proximity") != "DETECTED":
            return

        # Only an accepted decision can operate the servo.
        if not self.last_decision.get("accepted"):
            return

        if not self.last_decision.get("should_open"):
            return

        print("\nSmartBin accepted the interaction.")
        print("Waste:", self.last_decision.get("waste_class"))
        print(
            "Confidence:",
            f"{self.last_decision.get('confidence_percentage', 0):.2f}%"
        )

        # Lock before sending the command to prevent repeated
        # opening attempts while the same item remains detected.
        self.interaction_recorded = True

        if self.servo is None:
            success = False
        else:
            success = self.servo.open_lid()

        if success:
            self.interaction_latched = True

            print("SmartBin lid opened automatically.")

            # Record only successful qualifying interactions.
            try:
                self.log_interaction(
                    sensor_data,
                    self.last_decision
                )
            except Exception as error:
                print("Database logging error:", error)

        else:
            self.last_decision.update({
                "decision": "OPEN_FAILED",
                "accepted": False,
                "should_open": False,
                "reason": (
                    "The interaction met the AI and sensor conditions, "
                    "but Arduino did not confirm the lid-opening command."
                )
            })

            print("Lid could not be opened.")
            print("The interaction remains locked until the area clears.")

    # --------------------------------------------------
    # CAMERA DISPLAY
    # --------------------------------------------------

    def display_information(self, frame, sensor_data):
        height, width = frame.shape[:2]

        # Draw YOLO visual detections only.
        detections = self.get_yolo_detections()

        for detection in detections:
            x1, y1, x2, y2 = detection["box"]

            x1 = max(0, min(x1, width - 1))
            y1 = max(0, min(y1, height - 1))
            x2 = max(0, min(x2, width - 1))
            y2 = max(0, min(y2, height - 1))

            label = detection["class"]

            cv2.rectangle(
                frame,
                (x1, y1),
                (x2, y2),
                (255, 165, 0),
                2
            )

            cv2.putText(
                frame,
                label,
                (x1, max(y1 - 8, 20)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 165, 0),
                2
            )

        # Display the latest MobileNetV2 prediction continuously.
        if self.last_prediction:
            category = self.last_prediction.get(
                "class", "Unknown"
            )

            confidence_percentage = (
                self.get_classification_confidence_percentage()
            )

            classification_text = (
                f"Waste Classification: {category}"
            )

            if confidence_percentage is not None:
                confidence_text = (
                    f"Classification Confidence: "
                    f"{confidence_percentage:.1f}%"
                )
            else:
                confidence_text = (
                    "Classification Confidence: Unavailable"
                )

        else:
            classification_text = "Waste Classification: Waiting"
            confidence_text = "Classification Confidence: Waiting"

        if detections:
            first_detection = detections[0]

            object_text = (
                f"Object Detection: {first_detection['class']}"
            )

            if len(detections) > 1:
                object_text += f" | +{len(detections) - 1} more"

        elif self.yolo_error:
            object_text = "Object Detection: Unavailable"

        else:
            object_text = "Object Detection: No matching objects"

        distance = sensor_data.get("distance_cm")

        if distance is not None:
            try:
                distance_text = f"Distance: {float(distance):.1f} cm"
            except (TypeError, ValueError):
                distance_text = "Distance: Unavailable"
        else:
            distance_text = "Distance: Unavailable"

        proximity_text = (
            f"Proximity: {sensor_data.get('proximity', 'UNKNOWN')}"
        )

        bin_text = (
            "Bin: FULL"
            if sensor_data.get("bin_full", False)
            else "Bin: NOT FULL"
        )

        lid_text = (
            f"Lid: {sensor_data.get('lid_status', 'UNKNOWN')}"
        )

        decision_text = (
            f"Decision: {self.last_decision.get('decision', 'UNKNOWN')}"
        )

        lock_text = (
            "Interaction: LOCKED"
            if self.interaction_latched or self.interaction_recorded
            else "Interaction: READY"
        )

        lines = [
            classification_text,
            confidence_text,
            object_text,
            distance_text,
            proximity_text,
            bin_text,
            lid_text,
            decision_text,
            lock_text,
            self.last_decision.get("reason", "")
        ]

        y_position = 25

        for line in lines:
            cv2.putText(
                frame,
                str(line)[:85],
                (15, y_position),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (0, 255, 0),
                2
            )

            y_position += 27

        cv2.putText(
            frame,
            "SMARTBIN AI - INTEGRATED SYSTEM",
            (15, height - 15),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            2
        )

        return frame

    # --------------------------------------------------
    # FRAME PROCESSING
    # --------------------------------------------------

    def process_frame(self, frame, sensor_data, previous_proximity):
        current_time = time.time()

        current_proximity = sensor_data.get(
            "proximity", "UNKNOWN"
        )

        # Give the newest frame to the YOLO background worker.
        self.update_yolo_frame(frame)

        self.update_interaction_lock(sensor_data)

        # MobileNetV2 runs periodically regardless of proximity.
        # This keeps the classification and confidence visible
        # even when no object is near the ultrasonic sensor.
        should_predict = (
            current_time - self.last_prediction_time
            >= self.prediction_interval
        )

        if should_predict:
            self.perform_prediction(frame)

        # The decision engine uses the latest prediction together
        # with sensor data to decide whether an interaction is allowed.
        self.process_interaction(sensor_data)

        display_frame = self.display_information(
            frame.copy(),
            sensor_data
        )

        return display_frame, current_proximity

    # --------------------------------------------------
    # MAIN CAMERA LOOP
    # --------------------------------------------------

    def run(self):
        previous_proximity = "UNKNOWN"

        try:
            cv2.namedWindow(
                "SmartBin AI - Integrated System",
                cv2.WINDOW_NORMAL
            )

            while True:
                ret, frame = self.camera.read()

                if not ret:
                    print("Unable to read webcam frame.")
                    break

                sensor_data = self.arduino.get_latest_data()

                frame, previous_proximity = self.process_frame(
                    frame,
                    sensor_data,
                    previous_proximity
                )

                cv2.imshow(
                    "SmartBin AI - Integrated System",
                    frame
                )

                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

        except KeyboardInterrupt:
            print("\nSmartBin AI interrupted.")

        finally:
            self.stop()

    # --------------------------------------------------
    # SHUTDOWN
    # --------------------------------------------------

    def stop_yolo_worker(self):
        self._yolo_stop_event.set()

        if (
            self._yolo_thread is not None
            and self._yolo_thread.is_alive()
            and threading.current_thread() != self._yolo_thread
        ):
            self._yolo_thread.join(timeout=3)

        self._yolo_thread = None

    def stop(self):
        if self._stopped:
            return

        self._stopped = True

        self.stop_yolo_worker()

        if self.camera is not None:
            self.camera.release()
            self.camera = None

        cv2.destroyAllWindows()

        if self.arduino is not None:
            self.arduino.close()

        print("\nSmartBin AI stopped.")
