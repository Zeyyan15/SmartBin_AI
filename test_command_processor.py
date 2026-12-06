
from backend.command_processor import CommandProcessor

processor = CommandProcessor()

test_phrases = [
    "Open the dustbin",
    "Can you open the bin?",
    "Close the bin",
    "Please shut the dustbin",
    "What is the pen status?",
    "What is the condition of the bin?",
    "Identify the waste",
    "Recognize this item",
    "What was the last detected waste?",
    "Hello, how are you?",
    "I want to know the weather",
    "Tell me the pen status",
    "Check the pen status",
    "Please shut the dustbin",
    "Can you open the dustbin",
    "How full is the dustbin",
    "Classify this waste",
    "What did the bin detect last",
    "Turn on the television",
    "How is the weather today"
]

print("\n========== COMMAND TESTING ==========")

for phrase in test_phrases:

    result = processor.process(phrase)

    print("\nInput:", phrase)

    if result:
        print("Command:", result["command"])
        print("Matched phrase:", result["matched_phrase"])
        print(
            "Similarity:",
            round(result["similarity"], 4)
        )
        print("Response:", result["response"])

print("\n========== TESTING COMPLETED ==========")
