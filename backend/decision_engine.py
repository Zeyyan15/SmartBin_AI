
class DecisionEngine:

    def __init__(self, confidence_threshold=0.70):

        self.confidence_threshold = confidence_threshold

        self.waste_classes = [
            "cardboard",
            "glass",
            "metal",
            "paper",
            "plastic",
            "trash"
        ]

    def evaluate(self, sensor_data, prediction):
        """
        Evaluate whether a waste interaction is eligible.

        MobileNetV2 provides the waste classification.
        Arduino provides the sensor and proximity information.

        The interaction is accepted only when:
        - The ultrasonic sensor is healthy.
        - The bin is not full.
        - An object is detected near the bin.
        - The prediction contains a valid waste category.
        - Confidence meets the configured threshold.
        """

        result = {
            "decision": None,
            "accepted": False,
            "should_open": False,
            "reason": "",
            "waste_class": None,
            "confidence": None,
            "confidence_percentage": None
        }

        # --------------------------------------
        # 1. VALIDATE SENSOR DATA
        # --------------------------------------

        if not isinstance(sensor_data, dict):

            result["decision"] = "SENSOR_ERROR"
            result["reason"] = "Sensor data is unavailable."

            return result

        # --------------------------------------
        # 2. CHECK ULTRASONIC SENSOR HEALTH
        # --------------------------------------

        sensor_healthy = sensor_data.get(
            "distance_sensor_healthy", False
        )

        if not sensor_healthy:

            result["decision"] = "SENSOR_ERROR"
            result["reason"] = "Ultrasonic sensor is unavailable."

            return result

        # --------------------------------------
        # 3. CHECK BIN FULL STATUS
        # --------------------------------------

        bin_full = sensor_data.get("bin_full", False)

        if bin_full:

            result["decision"] = "BIN_FULL"
            result["reason"] = "Dustbin is full. Empty it first."

            return result

        # --------------------------------------
        # 4. CHECK OBJECT PROXIMITY
        # --------------------------------------

        proximity = sensor_data.get(
            "proximity", "UNKNOWN"
        )

        if proximity != "DETECTED":

            result["decision"] = "WAITING_FOR_OBJECT"
            result["reason"] = "No object detected near the dustbin."

            return result

        # --------------------------------------
        # 5. CHECK AI PREDICTION
        # --------------------------------------

        if not isinstance(prediction, dict) or not prediction:

            result["decision"] = "WAITING_FOR_PREDICTION"
            result["reason"] = "Waiting for AI waste recognition."

            return result

        waste_class = prediction.get("class")
        confidence = prediction.get("confidence")

        if waste_class is None or confidence is None:

            result["decision"] = "INVALID_PREDICTION"
            result["reason"] = "AI prediction is incomplete."

            return result

        # --------------------------------------
        # 6. VALIDATE WASTE CATEGORY
        # --------------------------------------

        waste_class = str(waste_class).lower().strip()

        if waste_class not in self.waste_classes:

            result["decision"] = "INVALID_CLASS"
            result["reason"] = "Unknown waste category."

            return result

        # --------------------------------------
        # 7. VALIDATE CONFIDENCE
        # --------------------------------------

        try:
            confidence = float(confidence)

        except (ValueError, TypeError):

            result["decision"] = "INVALID_CONFIDENCE"
            result["reason"] = "Invalid AI confidence value."

            return result

        if not 0.0 <= confidence <= 1.0:

            result["decision"] = "INVALID_CONFIDENCE"
            result["reason"] = "Confidence must be between 0 and 1."

            return result

        result["waste_class"] = waste_class
        result["confidence"] = confidence

        result["confidence_percentage"] = round(
            confidence * 100,
            2
        )

        # --------------------------------------
        # 8. CHECK CONFIDENCE THRESHOLD
        # --------------------------------------

        if confidence < self.confidence_threshold:

            result["decision"] = "LOW_CONFIDENCE"

            result["reason"] = (
                "AI confidence is below the required threshold. "
                "Please present the waste item more clearly."
            )

            return result

        # --------------------------------------
        # 9. ACCEPT INTERACTION
        # --------------------------------------

        result["decision"] = "ACCEPTED"
        result["accepted"] = True
        result["should_open"] = True

        result["reason"] = (
            "Object detected, bin available, sensor healthy, "
            "and AI prediction meets the confidence threshold."
        )

        return result

    def get_confidence_threshold(self):
        return self.confidence_threshold
