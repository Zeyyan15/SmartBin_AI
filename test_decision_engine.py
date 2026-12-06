
from backend.decision_engine import DecisionEngine


def main():

    engine = DecisionEngine(confidence_threshold=0.70)

    # Simulated Arduino sensor readings
    sensor_data = {
        "distance_cm": 10.5,
        "distance_sensor_healthy": True,
        "bin_full": False,
        "proximity": "DETECTED",
        "lid_status": "CLOSED"
    }

    # Simulated AI prediction
    prediction = {
        "class": "plastic",
        "confidence": 0.8873,
        "confidence_percentage": 88.73
    }

    print("====================================")
    print("     SMARTBIN AI DECISION TEST")
    print("====================================")

    # ----------------------------------
    # TEST 1: Valid waste interaction
    # ----------------------------------

    print("\nTEST 1: Valid interaction")

    result = engine.evaluate(
        sensor_data,
        prediction
    )

    print(result)

    # ----------------------------------
    # TEST 2: Bin is full
    # ----------------------------------

    print("\nTEST 2: Bin full")

    full_sensor = sensor_data.copy()
    full_sensor["bin_full"] = True

    result = engine.evaluate(
        full_sensor,
        prediction
    )

    print(result)

    # ----------------------------------
    # TEST 3: No object nearby
    # ----------------------------------

    print("\nTEST 3: No proximity")

    no_object_sensor = sensor_data.copy()
    no_object_sensor["proximity"] = "CLEAR"

    result = engine.evaluate(
        no_object_sensor,
        prediction
    )

    print(result)

    # ----------------------------------
    # TEST 4: Low AI confidence
    # ----------------------------------

    print("\nTEST 4: Low confidence")

    low_confidence_prediction = {
        "class": "plastic",
        "confidence": 0.45
    }

    result = engine.evaluate(
        sensor_data,
        low_confidence_prediction
    )

    print(result)

    # ----------------------------------
    # TEST 5: Sensor failure
    # ----------------------------------

    print("\nTEST 5: Sensor failure")

    faulty_sensor = sensor_data.copy()
    faulty_sensor["distance_sensor_healthy"] = False

    result = engine.evaluate(
        faulty_sensor,
        prediction
    )

    print(result)

    # ----------------------------------
    # TEST 6: Missing AI prediction
    # ----------------------------------

    print("\nTEST 6: Missing prediction")

    result = engine.evaluate(
        sensor_data,
        None
    )

    print(result)

    print("\n====================================")
    print("       ALL TESTS COMPLETED")
    print("====================================")


if __name__ == "__main__":
    main()
