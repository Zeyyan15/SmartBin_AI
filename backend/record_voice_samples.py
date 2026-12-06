
import sounddevice as sd
import soundfile as sf
import numpy as np
import os
import time

SAMPLE_RATE = 16000
DURATION = 4

OUTPUT_DIR = "data/voice_test"

COMMANDS = [
    "Open the lid",
    "Close the lid",
    "What is the status",
    "Identify the waste",
    "Is the bin full",
    "Open the dustbin",
    "Close the dustbin",
    "Tell me the last waste detected",
    "What type of waste is this",
    "Check the bin status",
]

def record_sample(index, phrase):

    filename = f"sample_{index:02d}.wav"
    filepath = os.path.join(OUTPUT_DIR, filename)

    print("\n--------------------------------")
    print(f"Recording {index}/{len(COMMANDS)}")
    print(f"Say: {phrase}")
    print("Get ready...")

    for count in [3, 2, 1]:
        print(count)
        time.sleep(1)

    print("RECORDING...")

    audio = sd.rec(
        int(DURATION * SAMPLE_RATE),
        samplerate=SAMPLE_RATE,
        channels=1,
        dtype="float32"
    )

    sd.wait()

    sf.write(filepath, audio, SAMPLE_RATE)

    print(f"Saved: {filepath}")


def main():

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print("SMARTBIN AI - VOICE TEST RECORDING")
    print("Use your normal speaking voice.")
    print("Speak clearly and naturally.")

    input("\nPress ENTER when you are ready...")

    for index, phrase in enumerate(COMMANDS, start=1):

        record_sample(index, phrase)

    print("\nAll recordings completed!")
    print(f"Files saved in: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
