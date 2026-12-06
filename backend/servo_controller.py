
class ServoController:
    def __init__(self, arduino_sensor):
        self.arduino = arduino_sensor
        self.last_command = None

    def send_command(
        self,
        command,
        expected_response=None,
        timeout=5
    ):
        self.last_command = command

        if expected_response is None:
            expected_response = "STATUS:OK"

        success = self.arduino.send_and_wait(
            command=command,
            expected_response=expected_response,
            timeout=timeout
        )

        return success

    def open_lid(self):
        print("\nOpening SmartBin lid...")

        success = self.send_command(
            "OPEN",
            expected_response="STATUS:OPEN",
            timeout=6
        )

        if success:
            self.arduino.data["lid_status"] = "OPEN"
            print("Lid opened successfully.")

        return success

    def close_lid(self):
        print("\nClosing SmartBin lid...")

        success = self.send_command(
            "CLOSE",
            expected_response="STATUS:CLOSED",
            timeout=6
        )

        if success:
            self.arduino.data["lid_status"] = "CLOSED"
            print("Lid closed successfully.")

        return success

    def get_status(self):
        print("\nChecking SmartBin status...")

        success = self.arduino.send_and_wait(
            command="STATUS",
            expected_response="SENSOR:OK",
            timeout=4,
            failure_prefixes=("ERROR:",)
        )

        if success:
            print("Arduino status received successfully.")
            return True

        # SENSOR:ERROR is also a valid status response, even though
        # it indicates that the ultrasonic sensor is unhealthy.
        data = self.arduino.get_latest_data()

        if not data["distance_sensor_healthy"]:
            print("Arduino responded, but the distance sensor is unhealthy.")
            return True

        print("Could not receive complete Arduino status.")
        return False
