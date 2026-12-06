
import time
from backend.sensor import ArduinoSensor


def main():

    print("====================================")
    print("     SMARTBIN AI SENSOR TEST")
    print("====================================")

    arduino = ArduinoSensor(port="COM11")

    if not arduino.connect():
        print("Could not connect to Arduino.")
        return

    try:
        while True:

            data = arduino.get_latest_data()

            print("\n---------- SENSOR READINGS ----------")

            print("Distance:",
                  data["distance_cm"], "cm")

            print("Distance Sensor Healthy:",
                  data["distance_sensor_healthy"])

            print("Bin Full:",
                  data["bin_full"])

            print("Proximity:",
                  data["proximity"])

            print("Lid Status:",
                  data["lid_status"])

            print("Last Event:",
                  data["last_event"])

            print("-------------------------------------")

            time.sleep(1)

    except KeyboardInterrupt:
        print("\nSensor test stopped.")

    finally:
        arduino.close()


if __name__ == "__main__":
    main()
