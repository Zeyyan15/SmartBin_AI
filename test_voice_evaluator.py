
from backend.voice_evaluator import calculate_wer, evaluate_and_save
from backend.database import SmartBinDatabase


reference = "Open the dustbin"

# Test 1: Perfect transcription
hypothesis_1 = "Open the dustbin"

# Test 2: One substitution
hypothesis_2 = "Open the bin"

# Test 3: One deletion
hypothesis_3 = "Open dustbin"

# Test 4: One insertion
hypothesis_4 = "Please open the dustbin"


tests = [
    ("Perfect", hypothesis_1),
    ("Substitution", hypothesis_2),
    ("Deletion", hypothesis_3),
    ("Insertion", hypothesis_4)
]


for name, hypothesis in tests:

    result = calculate_wer(reference, hypothesis)

    print(f"\n{name}")
    print("Recognized:", hypothesis)
    print("Substitutions:", result["substitutions"])
    print("Deletions:", result["deletions"])
    print("Insertions:", result["insertions"])
    print("WER:", f"{result['wer_percentage']:.2f}%")


# Save one sample evaluation to SQLite
db = SmartBinDatabase()

saved_result = evaluate_and_save(
    reference_text=reference,
    recognized_text=hypothesis_2,
    audio_file="manual_test.wav",
    model="base.en",
    transcription_time=1.25,
    database=db
)

print("\nSample evaluation saved.")
print("Database records:", db.get_voice_evaluations(limit=5))
