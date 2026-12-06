
from backend.database import SmartBinDatabase


def main():

    print("\n====================================")
    print("       SMARTBIN DATABASE TEST")
    print("====================================\n")

    # Initialize database
    db = SmartBinDatabase()

    # Insert a sample accepted interaction
    print("\n1. Inserting accepted event...")

    db.log_event(
        waste_class="paper",
        confidence=0.9787,
        distance_cm=10.5,
        proximity="DETECTED",
        bin_full=False,
        decision="ACCEPTED",
        reason="Valid waste prediction and bin available",
        lid_status="OPEN"
    )

    # Insert a sample rejected interaction
    print("\n2. Inserting rejected event...")

    db.log_event(
        waste_class="plastic",
        confidence=0.55,
        distance_cm=9.2,
        proximity="DETECTED",
        bin_full=False,
        decision="REJECTED",
        reason="LOW_CONFIDENCE",
        lid_status="CLOSED"
    )

    # Display total events
    print("\n3. Total recorded events:")

    print(db.get_total_events())

    # Display recent events
    print("\n4. Recent events:")

    events = db.get_recent_events()

    for event in events:
        print(event)

    # Display waste category summary
    print("\n5. Waste category summary:")

    summary = db.get_waste_summary()

    for item in summary:
        print(item)

    # Display daily summary
    print("\n6. Daily activity summary:")

    daily = db.get_daily_summary()

    for item in daily:
        print(item)

    print("\n====================================")
    print("       DATABASE TEST COMPLETED")
    print("====================================")


if __name__ == "__main__":
    main()
