
#include <Arduino.h>
#include <Servo.h>
#include <Wire.h>
#include <LiquidCrystal_I2C.h>
#include <ctype.h>
#include <string.h>

// ==========================================
// SMARTBIN AI - ARDUINO FIRMWARE
// Arduino Uno R3
// ==========================================

// ---------- HARDWARE PINS ----------

const int TRIG_PIN = 9;
const int ECHO_PIN = 10;

const int IR_SENSOR_PIN = 4;

const int SERVO_PIN = 11;

const int BUILTIN_LED_PIN = LED_BUILTIN;

// ---------- LCD CONFIGURATION ----------

LiquidCrystal_I2C lcd(0x27, 16, 2);

// ---------- SERVO CONFIGURATION ----------

Servo lidServo;

const int CLOSED_ANGLE = 0;
const int OPEN_ANGLE = 90;

int currentServoAngle = CLOSED_ANGLE;

bool lidOpen = false;

// Smooth servo movement settings
const int SERVO_STEP_DELAY = 10;

// ---------- SENSOR CONFIGURATION ----------

const int PROXIMITY_THRESHOLD = 15;

// IR sensor:
// LOW  = BIN FULL
// HIGH = BIN NOT FULL

bool binFull = false;

float currentDistance = -1.0;

bool objectNearby = false;
bool distanceSensorHealthy = false;

// ---------- TIMING ----------

const unsigned long SENSOR_INTERVAL = 250;
const unsigned long AUTO_CLOSE_TIME = 10000;

unsigned long lastSensorRead = 0;
unsigned long lidOpenedAt = 0;

// ---------- SERIAL CONFIGURATION ----------

const unsigned long SERIAL_BAUD_RATE = 115200;

char commandBuffer[32];
byte commandIndex = 0;


// ==========================================
// SMOOTH SERVO MOVEMENT
// ==========================================

void moveServoSmoothly(int targetAngle) {

    targetAngle = constrain(targetAngle, 0, 180);

    if (targetAngle > currentServoAngle) {

        for (int angle = currentServoAngle;
             angle <= targetAngle;
             angle++) {

            lidServo.write(angle);
            delay(SERVO_STEP_DELAY);
        }

    }
    else if (targetAngle < currentServoAngle) {

        for (int angle = currentServoAngle;
             angle >= targetAngle;
             angle--) {

            lidServo.write(angle);
            delay(SERVO_STEP_DELAY);
        }
    }

    currentServoAngle = targetAngle;
}


// ==========================================
// LCD FUNCTIONS
// ==========================================

void updateLCD() {

    lcd.setCursor(0, 0);

    if (binFull) {
        lcd.print("BOX FULL        ");
    }
    else if (lidOpen) {
        lcd.print("BOX OPEN        ");
    }
    else {
        lcd.print("BOX CLOSED      ");
    }

    lcd.setCursor(0, 1);

    if (distanceSensorHealthy) {
        lcd.print("Dist:");
        lcd.print(currentDistance, 1);
        lcd.print(" cm    ");
    }
    else {
        lcd.print("Dist: No Echo   ");
    }
}


// ==========================================
// BUILT-IN LED FUNCTION
// ==========================================

void updateLED() {

    // Built-in Arduino LED:
    // ON  = Lid open
    // OFF = Lid closed

    if (lidOpen && !binFull) {
        digitalWrite(BUILTIN_LED_PIN, HIGH);
    }
    else {
        digitalWrite(BUILTIN_LED_PIN, LOW);
    }
}


// ==========================================
// ULTRASONIC SENSOR
// ==========================================

float readDistance() {

    digitalWrite(TRIG_PIN, LOW);
    delayMicroseconds(2);

    digitalWrite(TRIG_PIN, HIGH);
    delayMicroseconds(10);

    digitalWrite(TRIG_PIN, LOW);

    unsigned long duration = pulseIn(
        ECHO_PIN,
        HIGH,
        30000
    );

    if (duration == 0) {
        return -1.0;
    }

    float distance = duration * 0.0343 / 2.0;

    return distance;
}


// ==========================================
// IR SENSOR - BIN FULL DETECTION
// ==========================================

void readIRSensor() {

    int irState = digitalRead(IR_SENSOR_PIN);

    bool previousState = binFull;

    binFull = (irState == LOW);

    if (previousState != binFull) {

        if (binFull) {
            Serial.println("EVENT:BIN_FULL");
        }
        else {
            Serial.println("EVENT:BIN_AVAILABLE");
        }

        updateLCD();
        updateLED();
    }
}


// ==========================================
// SENSOR DATA TRANSMISSION
// ==========================================

void sendSensorData() {

    // Distance reading

    if (distanceSensorHealthy) {

        Serial.print("DISTANCE:");
        Serial.println(currentDistance, 2);

    }
    else {

        Serial.println("DISTANCE:OUT_OF_RANGE");

    }

    // IR status

    if (binFull) {
        Serial.println("IR:FULL");
    }
    else {
        Serial.println("IR:NOT_FULL");
    }

    // Proximity status

    if (!distanceSensorHealthy) {
        Serial.println("PROXIMITY:UNKNOWN");
    }
    else if (objectNearby) {
        Serial.println("PROXIMITY:DETECTED");
    }
    else {
        Serial.println("PROXIMITY:CLEAR");
    }
}


// ==========================================
// OPEN LID
// ==========================================

void openLid() {

    // Prevent opening when bin is full

    if (binFull) {

        Serial.println("ERROR:BIN_FULL");

        updateLCD();
        updateLED();

        return;
    }

    // Prevent opening if distance sensor is not working

    if (!distanceSensorHealthy) {

        Serial.println("ERROR:DISTANCE_SENSOR");

        return;
    }

    if (lidOpen) {

        Serial.println("STATUS:OPEN");

        return;
    }

    // Open the lid gradually

    moveServoSmoothly(OPEN_ANGLE);

    lidOpen = true;

    lidOpenedAt = millis();

    updateLCD();
    updateLED();

    Serial.println("STATUS:OPEN");
}


// ==========================================
// CLOSE LID
// ==========================================

void closeLid() {

    // Do not close if the sensor is unavailable

    if (!distanceSensorHealthy) {

        Serial.println("STATUS:BLOCKED_SENSOR");

        return;
    }

    // Do not close while someone is nearby

    if (objectNearby) {

        Serial.println("STATUS:BLOCKED");

        return;
    }

    if (!lidOpen) {

        Serial.println("STATUS:CLOSED");

        return;
    }

    // Close the lid gradually

    moveServoSmoothly(CLOSED_ANGLE);

    lidOpen = false;

    updateLCD();
    updateLED();

    Serial.println("STATUS:CLOSED");
}


// ==========================================
// PROCESS PYTHON COMMANDS
// ==========================================

void processCommand(char* command) {

    // Convert command to uppercase

    for (int i = 0; command[i] != '\0'; i++) {

        command[i] = toupper((unsigned char)command[i]);

    }

    if (strcmp(command, "OPEN") == 0) {

        openLid();

    }

    else if (strcmp(command, "CLOSE") == 0) {

        closeLid();

    }

    else if (strcmp(command, "STATUS") == 0) {

        Serial.print("STATUS:");

        Serial.println(lidOpen ? "OPEN" : "CLOSED");

        Serial.print("IR:");

        Serial.println(binFull ? "FULL" : "NOT_FULL");

        Serial.print("SENSOR:");

        Serial.println(
            distanceSensorHealthy ? "OK" : "ERROR"
        );

    }

    else if (strcmp(command, "PING") == 0) {

        Serial.println("PONG");

    }

    else {

        Serial.println("ERROR:UNKNOWN_COMMAND");

    }
}


// ==========================================
// SERIAL COMMAND READER
// ==========================================

void readSerialCommands() {

    while (Serial.available() > 0) {

        char incomingChar = Serial.read();

        if (incomingChar == '\n' || incomingChar == '\r') {

            if (commandIndex > 0) {

                commandBuffer[commandIndex] = '\0';

                processCommand(commandBuffer);

                commandIndex = 0;

            }

        }

        else {

            if (commandIndex < sizeof(commandBuffer) - 1) {

                commandBuffer[commandIndex++] = incomingChar;

            }
            else {

                commandIndex = 0;

                Serial.println("ERROR:COMMAND_TOO_LONG");

            }

        }
    }
}


// ==========================================
// AUTOMATIC SAFETY CLOSE
// ==========================================

void automaticCloseCheck() {

    if (!lidOpen) {
        return;
    }

    if (millis() - lidOpenedAt >= AUTO_CLOSE_TIME) {

        if (!distanceSensorHealthy) {
            return;
        }

        if (!objectNearby) {

            Serial.println("EVENT:AUTO_CLOSE");

            closeLid();

        }

        // If an object is nearby, keep the lid open.
        // Check again during the next loop.

    }
}


// ==========================================
// SETUP
// ==========================================

void setup() {

    // Serial communication

    Serial.begin(SERIAL_BAUD_RATE);

    // Ultrasonic sensor

    pinMode(TRIG_PIN, OUTPUT);
    pinMode(ECHO_PIN, INPUT);

    digitalWrite(TRIG_PIN, LOW);

    // IR sensor

    pinMode(IR_SENSOR_PIN, INPUT);

    // Built-in LED

    pinMode(BUILTIN_LED_PIN, OUTPUT);

    digitalWrite(BUILTIN_LED_PIN, LOW);

    // Servo

    lidServo.attach(SERVO_PIN);

    currentServoAngle = CLOSED_ANGLE;

    lidServo.write(CLOSED_ANGLE);

    lidOpen = false;

    // LCD

    lcd.init();
    lcd.backlight();

    lcd.setCursor(0, 0);
    lcd.print("SMARTBIN AI");

    lcd.setCursor(0, 1);
    lcd.print("Initializing...");

    // Initial sensor readings

    readIRSensor();

    currentDistance = readDistance();

    distanceSensorHealthy = (currentDistance > 0);

    objectNearby = (
        distanceSensorHealthy &&
        currentDistance <= PROXIMITY_THRESHOLD
    );

    updateLCD();
    updateLED();

    Serial.println("SMARTBIN_READY");

    Serial.println("STATUS:CLOSED");

}


// ==========================================
// MAIN LOOP
// ==========================================

void loop() {

    // 1. Read commands from Python

    readSerialCommands();

    // 2. Read sensors periodically

    unsigned long currentTime = millis();

    if (currentTime - lastSensorRead >= SENSOR_INTERVAL) {

        lastSensorRead = currentTime;

        // Read ultrasonic sensor

        currentDistance = readDistance();

        distanceSensorHealthy = (currentDistance > 0);

        objectNearby = (
            distanceSensorHealthy &&
            currentDistance <= PROXIMITY_THRESHOLD
        );

        // Read IR sensor

        readIRSensor();

        // Send readings to Python

        sendSensorData();

        // Update LCD

        updateLCD();

    }

    // 3. Automatic safety close

    automaticCloseCheck();

}
