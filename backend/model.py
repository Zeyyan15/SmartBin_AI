
import json
from pathlib import Path

import cv2
import numpy as np
import tensorflow as tf

from PIL import Image


# ==========================================
# PATH CONFIGURATION
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

MODEL_PATH = PROJECT_ROOT / "models" / "smartbin_mobilenetv2.keras"
LABELS_PATH = PROJECT_ROOT / "models" / "class_labels.json"
METADATA_PATH = PROJECT_ROOT / "models" / "model_metadata.json"

IMAGE_SIZE = (224, 224)


# ==========================================
# WASTE CLASSIFIER
# ==========================================

class WasteClassifier:

    def __init__(self):

        print("Loading SmartBin AI model...")

        if not MODEL_PATH.exists():
            raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

        if not LABELS_PATH.exists():
            raise FileNotFoundError(f"Labels not found: {LABELS_PATH}")

        # Load trained model
        self.model = tf.keras.models.load_model(
            MODEL_PATH,
            compile=False
        )

        # Load class labels
        with open(LABELS_PATH, "r") as file:
            label_data = json.load(file)

        self.class_names = [
            label_data[str(i)]
            for i in range(len(label_data))
        ]

        # Load metadata
        self.metadata = {}

        if METADATA_PATH.exists():
            with open(METADATA_PATH, "r") as file:
                self.metadata = json.load(file)

        print("Model loaded successfully!")
        print("Available classes:", self.class_names)

    # ======================================
    # IMAGE PREPROCESSING
    # ======================================

    def preprocess_image(self, image):

        # Image provided as file path
        if isinstance(image, (str, Path)):

            image = Image.open(image).convert("RGB")

        # Image provided as PIL Image
        if isinstance(image, Image.Image):

            image = image.convert("RGB")
            image = image.resize(IMAGE_SIZE)

            image_array = np.asarray(
                image,
                dtype=np.float32
            )

        # Image provided as OpenCV NumPy array
        elif isinstance(image, np.ndarray):

            if image.ndim == 2:
                image = cv2.cvtColor(
                    image,
                    cv2.COLOR_GRAY2RGB
                )

            elif image.ndim == 3 and image.shape[2] == 3:

                # OpenCV webcam frames are BGR.
                image = cv2.cvtColor(
                    image,
                    cv2.COLOR_BGR2RGB
                )

            else:
                raise ValueError("Unsupported NumPy image shape.")

            image = Image.fromarray(image.astype(np.uint8))
            image = image.resize(IMAGE_SIZE)

            image_array = np.asarray(
                image,
                dtype=np.float32
            )

        else:
            raise TypeError("Unsupported image format.")

        # Add batch dimension
        image_array = np.expand_dims(
            image_array,
            axis=0
        )

        return image_array

    # ======================================
    # WASTE PREDICTION
    # ======================================

    def predict(self, image):

        processed_image = self.preprocess_image(image)

        predictions = self.model.predict(
            processed_image,
            verbose=0
        )[0]

        predicted_index = int(np.argmax(predictions))

        predicted_class = self.class_names[predicted_index]

        confidence = float(predictions[predicted_index])

        probabilities = {
            category: float(predictions[i])
            for i, category in enumerate(self.class_names)
        }

        return {
            "class": predicted_class,
            "confidence": confidence,
            "confidence_percentage": round(confidence * 100, 2),
            "probabilities": probabilities
        }
