
from backend.camera import SmartBinCamera


def main():

    print("====================================")
    print("       SMARTBIN AI TEST")
    print("====================================")

    try:

        smartbin = SmartBinCamera(
            camera_index=0,
            arduino_port="COM11"
        )

        smartbin.start()

    except Exception as error:

        print("\nSmartBin Error:", error)


if __name__ == "__main__":
    main()
