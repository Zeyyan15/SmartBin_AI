
from backend.sensor import ArduinoSensor
from backend.servo_controller import ServoController


def main():

    print("====================================")
    print("       SMARTBIN SERVO CONTROL")
    print("====================================")

    arduino = ArduinoSensor(port="COM11")

    if not arduino.connect():
        print("Could not connect to Arduino.")
        return

    servo = ServoController(arduino)

    try:

        while True:

            print("\n========== SMARTBIN MENU ==========")
            print("1. Read sensor data")
            print("2. Open lid")
            print("3. Close lid")
            print("4. Check Arduino status")
            print("5. Exit")

            choice = input("Enter choice: ").strip()

            if choice == "1":

                data = arduino.get_latest_data()

                print("\nSensor readings:")
                print("Distance:", data["distance_cm"], "cm")
                print("Bin full:", data["bin_full"])
                print("Proximity:", data["proximity"])
                print("Lid:", data["lid_status"])

            elif choice == "2":

                servo.open_lid()

            elif choice == "3":

                servo.close_lid()

            elif choice == "4":

                servo.get_status()

            elif choice == "5":

                print("Exiting SmartBin test.")
                break

            else:

                print("Invalid choice.")

    except KeyboardInterrupt:
        print("\nTest interrupted.")

    finally:
        arduino.close()


if __name__ == "__main__":
    main()
