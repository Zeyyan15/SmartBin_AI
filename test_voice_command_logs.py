
from backend.database import SmartBinDatabase

db = SmartBinDatabase()

# Test a successfully recognized command
db.log_voice_command(
    recognized_text="Open the dustbin",
    detected_command="OPEN",
    similarity=1.0,
    matched_phrase="open the dustbin",
    match_type="EXACT",
    threshold=0.74,
    margin=0.20,
    command_accepted=True
)

# Test a semantically recognized command
db.log_voice_command(
    recognized_text="Close the dust",
    detected_command="CLOSE",
    similarity=0.8614,
    matched_phrase="close the dustbin",
    match_type="SEMANTIC",
    threshold=0.74,
    margin=0.12,
    command_accepted=True
)

# Test a rejected command
db.log_voice_command(
    recognized_text="What is the interest",
    detected_command="UNKNOWN",
    similarity=0.42,
    matched_phrase=None,
    match_type="REJECTED",
    threshold=0.70,
    margin=0.02,
    command_accepted=False
)

print("\nVOICE COMMAND LOGS")
for record in db.get_voice_command_logs(limit=5):
    print(record)

print("\nVOICE COMMAND SUMMARY")
print(db.get_voice_command_summary())
