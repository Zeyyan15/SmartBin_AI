from backend.database import SmartBinDatabase

db = SmartBinDatabase()

print("\nLATEST VOICE COMMANDS")

for record in db.get_voice_command_logs(limit=10):
    print(record)

print("\nVOICE COMMAND SUMMARY")
print(db.get_voice_command_summary())