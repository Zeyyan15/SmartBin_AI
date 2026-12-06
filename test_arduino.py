
import serial
import time

PORT = "COM11"
BAUD_RATE = 115200

def main():
    print("Connecting to SmartBin Arduino...")

    try:
        arduino = serial.Serial(
            PORT,
            BAUD_RATE,
            timeout=2
        )

        time.sleep(2)

        print("Connected successfully!\n")

        # Read startup messages
        while arduino.in_waiting:
            print(arduino.readline().decode(
                "utf-8", errors="replace"
            ).strip())

        while True:
            print("\n===== SMARTBIN SERVO TEST =====")
            print("1. Check connection (PING)")
            print("2. Check status")
            print("3. Open lid")
            print("4. Close lid")
            print("5. Exit")

            choice = input("Enter choice: ")

            commands = {
                "1": "PING",
                "2": "STATUS",
                "3": "OPEN",
                "4": "CLOSE"
            }

            if choice == "5":
                break

            if choice not in commands:
                print("Invalid choice.")
                continue

            command = commands[choice]

            arduino.write((command + "\n").encode())

            time.sleep(0.5)

            print("\nArduino response:")

            while arduino.in_waiting:
                response = arduino.readline().decode(
                    "utf-8", errors="replace"
                ).strip()

                if response:
                    print(response)

        arduino.close()
        print("Connection closed.")

    except serial.SerialException as error:
        print("Serial connection error:", error)

if __name__ == "__main__":
    main()
