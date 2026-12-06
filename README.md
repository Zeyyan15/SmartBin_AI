# ♻️ SmartBin AI — AI-Powered Smart Waste Segregation System

<p align="center">
  <strong>Making waste segregation smarter through Artificial Intelligence, Computer Vision, and IoT.</strong>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.x-blue?logo=python&logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/TensorFlow-Machine%20Learning-orange?logo=tensorflow&logoColor=white" alt="TensorFlow">
  <img src="https://img.shields.io/badge/OpenCV-Computer%20Vision-green?logo=opencv&logoColor=white" alt="OpenCV">
  <img src="https://img.shields.io/badge/YOLO11-Object%20Detection-purple" alt="YOLO11">
  <img src="https://img.shields.io/badge/Streamlit-Dashboard-red?logo=streamlit&logoColor=white" alt="Streamlit">
  <img src="https://img.shields.io/badge/Arduino-Uno-00979D?logo=arduino&logoColor=white" alt="Arduino">
  <img src="https://img.shields.io/badge/Platform- Windows-lightgrey?logo=windows&logoColor=white" alt="Windows">
</p>

---

## 📌 Overview

**SmartBin AI** is an intelligent waste segregation system that combines deep learning, computer vision, sensor-based automation, and embedded hardware to make waste disposal more efficient.

The system uses a camera to observe waste items and a trained **MobileNetV2 image classification model** to identify their categories. An ultrasonic sensor detects whether an item is close enough for interaction, while an IR sensor monitors the bin's fullness.

Once the system verifies that an item is eligible for disposal, it communicates with an Arduino Uno to operate a servo-controlled lid. A Streamlit dashboard provides system monitoring, classification results, sensor information, interaction history, and voice-assistant functionality.

The project also integrates **YOLO11n** for separate visual object detection. YOLO provides additional visual information and operates independently of the waste classification and hardware decision process.

The main objective is to reduce manual effort in waste disposal while demonstrating how AI and IoT can work together in a practical real-world application.

## ✨ Key Features

### 🧠 AI-Based Waste Classification
- Uses a custom-trained MobileNetV2 deep learning model.
- Classifies waste into six categories:
  - Cardboard
  - Glass
  - Metal
  - Paper
  - Plastic
  - Trash
- Displays the predicted category and confidence score.
- Evaluates predictions against a minimum confidence threshold before accepting an interaction.

### 👁️ Computer Vision and Object Detection
- Uses OpenCV for camera input and image processing.
- Integrates YOLO11n for additional object detection.
- Uses a separate YOLO detection process for supported COCO object classes.
- Keeps YOLO object detection independent of the primary waste classification and hardware decision logic.

### 📡 IoT-Based Sensor Monitoring
- HC-SR04 ultrasonic sensor detects nearby objects.
- IR sensor monitors whether the bin is full.
- Arduino Uno receives commands and manages hardware interaction.
- Sensor readings are used to determine whether disposal is permitted.

### ⚙️ Automatic Lid Control
- Uses an SG90 servo motor to operate the bin lid.
- Opens the lid only after the decision engine accepts an interaction.
- Prevents repeated logging of the same accepted interaction.
- Re-enables interaction after the item is removed and the lid returns to its closed state.

### 🎙️ Voice Assistant
- Includes a voice assistant for interacting with the SmartBin system.
- Supports voice-command processing and system-related responses.
- Maintains separate voice-command logs and evaluation records.

### 📊 Interactive Dashboard
- Built using Streamlit.
- Displays classification results and confidence.
- Shows sensor and bin status.
- Provides system controls and monitoring.
- Includes interaction history and analytics.
- Integrates voice-assistant functionality.

### 🗄️ Database and Event Logging
- Uses SQLite for local data storage.
- Records accepted waste interactions.
- Stores information such as waste category, confidence, sensor readings, decision status, and lid status.
- Maintains separate voice-command and voice-evaluation records.

---

## 🏗️ System Architecture

SmartBin AI consists of four main layers:

| Layer | Components | Responsibility |
|---|---|---|
| AI and Computer Vision | MobileNetV2, YOLO11n, OpenCV | Waste classification and visual object detection |
| Decision and Processing | Python backend, Decision Engine | Validates predictions and sensor conditions |
| Hardware and IoT | Arduino Uno, HC-SR04, IR sensor, SG90 | Sensor monitoring and automatic lid control |
| Application and Storage | Streamlit, SQLite, Voice Assistant | Dashboard, interaction history, and voice functionality |

### 🔄 System Workflow

```mermaid
flowchart TD
    A[Waste Item] --> B[Camera Input]
    B --> C[OpenCV Processing]
    C --> D[MobileNetV2 Classification]
    C --> E[YOLO11n Object Detection]

    D --> F[Prediction and Confidence]
    F --> G[Decision Engine]

    H[HC-SR04 Ultrasonic Sensor] --> G
    I[IR Fullness Sensor] --> G

    G --> J{Interaction Accepted?}

    J -->|Yes| K[Send Command to Arduino]
    K --> L[Activate Servo Motor]
    L --> M[Open Bin Lid]
    M --> N[Log Accepted Interaction]

    J -->|No| O[Keep Lid Closed]

    D --> P[Streamlit Dashboard]
    E --> P
    G --> P
    N --> Q[SQLite Database]
    Q --> P

    R[Voice Assistant] <--> P
```

**Important:** MobileNetV2 is the primary waste classifier and supplies the prediction used by the decision engine. YOLO11n performs separate visual object detection and does not control the classification result or hardware decision.

---

## 🧠 AI Models

### 1. MobileNetV2 — Waste Classification

MobileNetV2 is the primary deep learning model used to classify waste images.

| Property | Details |
|---|---|
| Architecture | MobileNetV2 |
| Framework | TensorFlow / Keras |
| Input Size | 224 × 224 |
| Number of Classes | 6 |
| Model File | `models/smartbin_mobilenetv2.keras` |
| Test Accuracy | 82.63% |
| Test Loss | 0.5159 |

**Supported classes:**

`cardboard`, `glass`, `metal`, `paper`, `plastic`, `trash`

The model's prediction confidence is evaluated by the decision engine. A prediction must meet the configured minimum confidence threshold of 70% before an interaction can be accepted.

### 2. YOLO11n — Object Detection

YOLO11n is integrated as a separate object detection component.

| Property | Details |
|---|---|
| Model | YOLO11n |
| Framework | Ultralytics |
| Model File | `yolo11n.pt` |
| Execution | CPU mode |
| Purpose | Additional visual object detection |

The current implementation uses selected COCO object classes, including:

- Bottle
- Wine glass
- Book

YOLO11n does not replace MobileNetV2. It provides an additional visual detection capability without changing the waste classification or Arduino decision process.

---

## 🔌 Hardware Components

| Component | Purpose |
|---|---|
| Arduino Uno R3 | Main hardware controller |
| HC-SR04 Ultrasonic Sensor | Detects nearby objects |
| IR Sensor | Detects bin fullness |
| SG90 Servo Motor | Controls the lid |
| USB Camera / Webcam | Captures waste images |
| LED | Hardware status indication |
| LCD Display | Displays hardware information |

### 📍 Arduino Pin Configuration

The current hardware configuration is:

| Component | Arduino Pin | Description |
|---|---|---|
| HC-SR04 TRIG | D9 | Trigger signal |
| HC-SR04 ECHO | D10 | Echo signal |
| IR Sensor OUT | D4 | Bin fullness detection |
| SG90 Servo Signal | D11 | Servo control |
| LED | D13 | Status indication |
| LCD SDA | A4 | I2C data |
| LCD SCL | A5 | I2C clock |
| LCD I2C Address | 0x27 | Display address |

**IR sensor logic:**
- `LOW` = Bin Full
- `HIGH` = Bin Not Full

> **Note:** Check the voltage and current requirements of every component before wiring. Use an appropriate power supply for the servo if required, and ensure a common ground between connected hardware.

---

## ⚙️ Decision Engine

The decision engine is responsible for determining whether a detected waste item can trigger the automatic lid mechanism.

An interaction is accepted only when all required conditions are satisfied:

| Condition | Requirement |
|---|---|
| Sensor Health | Sensors must be working correctly |
| Bin Status | Bin must not be full |
| Proximity | Ultrasonic sensor must detect an object |
| Waste Classification | A valid waste category must be predicted |
| Confidence | Prediction confidence must be at least 70% |

### Decision Process

```mermaid
flowchart TD
    A[Receive Prediction and Sensor Data] --> B{Sensors Healthy?}
    B -->|No| X[Reject Interaction]
    B -->|Yes| C{Bin Full?}

    C -->|Yes| X
    C -->|No| D{Object Detected?}

    D -->|No| X
    D -->|Yes| E{Valid Waste Class?}

    E -->|No| X
    E -->|Yes| F{Confidence >= 70%?}

    F -->|No| X
    F -->|Yes| G[Accept Interaction]

    G --> H[Open Servo-Controlled Lid]
    H --> I[Record Accepted Event]
```

### Interaction Lock and Rearming

To prevent duplicate interactions:

1. Once an interaction is accepted and the servo successfully opens the lid, the system locks further acceptance for that item.
2. The system waits for the item to leave.
3. The lid must return to the closed state.
4. Proximity must remain clear for two seconds.
5. Once these conditions are met, the system allows a new interaction.

Low-confidence predictions are not accepted or logged as successful disposal events. The classifier continues evaluating subsequent predictions until an eligible prediction is obtained.

---

## 🛠️ Technology Stack

### Software and AI

| Technology | Usage |
|---|---|
| Python | Main application and backend |
| TensorFlow / Keras | MobileNetV2 classification |
| Ultralytics | YOLO11n object detection |
| OpenCV | Camera access and image processing |
| NumPy | Numerical operations |
| Streamlit | Interactive dashboard |
| SQLite | Local database |
| PySerial | Serial communication with Arduino |

### Hardware and Embedded Development

| Technology | Usage |
|---|---|
| Arduino Uno R3 | Hardware control |
| Arduino C++ | Embedded firmware |
| PlatformIO | Arduino project environment |
| HC-SR04 | Distance measurement |
| IR Sensor | Fullness detection |
| SG90 | Servo motor control |

---

## 📁 Project Structure

```text
SmartBin_AI/
│
├── api/
│   ├── __init__.py
│   └── main.py
│
├── arduino/
│   ├── src/
│   │   └── main.cpp
│   ├── platformio.ini
│   └── .gitignore
│
├── backend/
│   ├── utils/
│   ├── camera.py
│   ├── command_processor.py
│   ├── compare_asr.py
│   ├── config.py
│   ├── dashboard_controller.py
│   ├── database.py
│   ├── decision_engine.py
│   ├── model.py
│   ├── record_voice_samples.py
│   ├── sensor.py
│   ├── servo_controller.py
│   ├── voice_assistant.py
│   └── voice_evaluator.py
│
├── dashboard/
│   └── app.py
│
├── data/
│   └── voice_test/
│       ├── asr_comparison.csv
│       └── sample_*.wav
│
├── database/
│
├── docs/
│
├── exports/
│
├── logs/
│
├── models/
│   ├── smartbin_mobilenetv2.keras
│   ├── class_labels.json
│   ├── model_metadata.json
│   └── yolo11n/
│       ├── yolo_class_labels.json
│       └── yolo_model_metadata.json
│
├── tests/
│
├── yolo11n.pt
├── requirements.txt
├── README.md
└── .gitignore
```

---

## 🚀 Installation and Setup

### Prerequisites

Before running SmartBin AI, make sure you have:

- Python installed.
- Git installed.
- Arduino IDE or PlatformIO.
- Arduino Uno R3.
- Required sensors and servo motor.
- A USB camera or webcam.
- A working USB connection between the computer and Arduino.

### 1. Clone the Repository

```bash
git clone https://github.com/Zeyyan15/SmartBin_AI.git
```

Navigate into the project directory:

```bash
cd SmartBin_AI
```

### 2. Create a Virtual Environment

```bash
python -m venv .venv
```

Activate the environment on Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

### 3. Install Dependencies

```bash
pip install --upgrade pip
```

Install the project dependencies:

```bash
pip install -r requirements.txt
```

### 4. Verify Model Files

Make sure the following files are present:

```text
models/smartbin_mobilenetv2.keras
yolo11n.pt
models/class_labels.json
models/model_metadata.json
```

These model files are required for the AI components to load correctly.

### 5. Configure Arduino

1. Open the project in VS Code with PlatformIO or use the Arduino development environment.
2. Open `arduino/src/main.cpp`.
3. Check the configured hardware pin assignments.
4. Connect the Arduino Uno to your computer.
5. Select the correct board and serial port.
6. Build and upload the firmware.

The serial port depends on your computer. For example, the device may appear as `COM11` on Windows, but this can differ between systems.

Make sure the Python serial configuration uses the same port and baud rate as the Arduino firmware.

### 6. Connect the Hardware

Connect the ultrasonic sensor, IR sensor, servo, LED, and LCD according to the pin configuration table above.

Check all wiring and power connections before starting the application.

---

## ▶️ Running the Application

After installing dependencies and uploading the Arduino firmware, activate the virtual environment and navigate to the project directory.

Run the Streamlit dashboard:

```bash
streamlit run dashboard/app.py
```

The application will initialize its backend components, including:

- MobileNetV2 waste classification model
- YOLO11n object detection model
- Arduino serial communication
- Sensor monitoring
- Camera processing
- Database interaction
- Dashboard and voice-assistant functionality

The camera feed is displayed in a separate OpenCV window, while the Streamlit interface provides dashboard controls, status information, and analytics.

**Important:** Do not run `backend/camera.py` separately while the Streamlit application is running. Both processes may attempt to access the same camera or Arduino serial port.

To stop the application, use the `Q` key in the OpenCV camera window and allow the application to close its hardware connections.

---

## 📊 Database and Data Storage

SmartBin AI uses SQLite for storing system information locally.

The database maintains records related to:

- Waste disposal interactions
- Predicted waste category
- Classification confidence
- Sensor readings
- Proximity status
- Decision results
- Lid status
- Voice-command logs
- Voice evaluation records

The local database is generated and maintained by the application. It is intentionally excluded from the Git repository so that personal runtime records and test data are not uploaded.

---

## 🧪 Testing

The repository contains test files for different components of the system.

Current test coverage areas include:

- Arduino communication
- Camera functionality
- Command processing
- Database operations
- Decision engine
- Waste classification model
- Sensor communication
- Servo control
- Voice assistant
- Voice-command logging
- Voice evaluation

Individual test scripts are available in the project root, with additional tests inside the `tests/` directory.

For example:

```bash
python test_decision_engine.py
```

```bash
python test_model.py
```

```bash
python test_sensor.py
```

Some hardware-related tests require the actual Arduino and connected components. Test availability does not imply that every test has been executed on every hardware configuration.

---

## ⚠️ Troubleshooting

| Problem | Possible Solution |
|---|---|
| Arduino connection fails | Check the USB cable, COM port, and serial configuration |
| Camera does not open | Check camera permissions and close other applications using it |
| Model loading fails | Verify that the required model files exist in their expected directories |
| YOLO model fails to load | Check the `yolo11n.pt` file and installed Ultralytics dependencies |
| Servo does not move | Check the signal pin, power supply, and common ground |
| Bin status is incorrect | Verify the IR sensor wiring and its LOW/HIGH logic |
| Ultrasonic readings are incorrect | Check TRIG/ECHO wiring and sensor power |
| Dashboard does not start | Activate the virtual environment and install `requirements.txt` dependencies |
| Camera feed becomes slow | Check CPU usage and make sure no second process is using the camera or serial port |

---

## 🔒 Important Implementation Notes

- MobileNetV2 is the primary waste classification model.
- YOLO11n is used separately for object detection.
- Hardware interaction is controlled by the Python decision engine.
- The bin does not open solely because an object is detected by the camera.
- Sensor conditions, bin fullness, classification validity, and confidence are checked before acceptance.
- Accepted interactions are logged only after successful servo opening.
- The local SQLite database is not included in the public repository.
- The application currently supports CPU-based YOLO inference.

---

## 🔮 Future Improvements

Potential future development areas include:

- Expanding the waste classification dataset and improving model performance.
- Adding more waste categories.
- Improving classification robustness under different lighting conditions.
- Adding cloud-based analytics and remote monitoring.
- Introducing long-term waste statistics and reporting.
- Improving voice interaction and multilingual support.
- Developing a more compact standalone hardware deployment.

---

## 👨‍💻 Development and Contributors

**Project:** SmartBin AI — AI Product Design and Development

**Repository:** [github.com/Zeyyan15/SmartBin_AI](https://github.com/Zeyyan15/SmartBin_AI)

**Developed by:**  
- Zeyyan  
- Mursaleen  
- Talha  

*Update contributor names and roles according to the final project contribution record.*

---

## 📜 License

No license has currently been specified for this repository.

If you intend to make the project open source, add an appropriate `LICENSE` file and update this section.

---

<p align="center">
  <strong>♻️ SmartBin AI — Smarter Waste Management Through AI and IoT.</strong>
</p>

<p align="center">
  Made with ❤️ using Python, Deep Learning, Computer Vision, and Arduino.
</p>
