
from backend.voice_assistant import VoiceAssistant
import time


def handle_command(result):
    print("\n========== COMMAND RESULT ==========")
    print("Recognized:", result["recognized_text"])
    print("Command:", result["command"])
    print("Response:", result["response"])
    print("====================================")


assistant = VoiceAssistant(on_command=handle_command)

try:
    assistant.start()

    while True:
        time.sleep(0.5)

except KeyboardInterrupt:
    print("\nStopping voice assistant...")

finally:
    assistant.stop()
