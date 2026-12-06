
from pathlib import Path

from backend.model import WasteClassifier


def main():

    print("\n========== SMARTBIN AI ==========")
    print("Waste Classification Test")
    print("================================\n")

    # Load classifier
    classifier = WasteClassifier()

    # Ask user to select an image
    image_path = input(
        "Enter the image path: "
    ).strip().strip('"')

    image_path = Path(image_path)

    if not image_path.exists():
        print("Error: Image not found!")
        return

    # Run prediction
    result = classifier.predict(image_path)

    print("\n========== PREDICTION ==========")

    print("Waste Category:", result["class"])

    print(
        "Confidence:",
        str(result["confidence_percentage"]) + "%"
    )

    print("\nAll Class Probabilities:")

    for category, probability in result["probabilities"].items():

        print(
            f"{category:12s}: {probability * 100:.2f}%"
        )

    print("\n================================")


if __name__ == "__main__":
    main()
