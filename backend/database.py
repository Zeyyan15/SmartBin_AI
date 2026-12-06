
import sqlite3
from pathlib import Path
from datetime import datetime

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATABASE_PATH = PROJECT_ROOT / "data" / "smartbin.db"


class SmartBinDatabase:

    def __init__(self, db_path=DATABASE_PATH):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.initialize_database()

    def get_connection(self):
        connection = sqlite3.connect(self.db_path)
        connection.row_factory = sqlite3.Row
        return connection

    def initialize_database(self):

        events_query = """
        CREATE TABLE IF NOT EXISTS events (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT NOT NULL,
            waste_class TEXT,
            confidence REAL,
            distance_cm REAL,
            proximity TEXT,
            bin_full INTEGER,
            decision TEXT NOT NULL,
            reason TEXT,
            lid_status TEXT
        )
        """

        voice_evaluation_query = """
        CREATE TABLE IF NOT EXISTS voice_evaluations (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT NOT NULL,
            audio_file TEXT,
            model TEXT NOT NULL,
            reference_text TEXT NOT NULL,
            recognized_text TEXT,
            substitutions INTEGER DEFAULT 0,
            deletions INTEGER DEFAULT 0,
            insertions INTEGER DEFAULT 0,
            reference_words INTEGER DEFAULT 0,
            wer REAL DEFAULT 0,
            transcription_time REAL
        )
        """

        voice_command_query = """
        CREATE TABLE IF NOT EXISTS voice_command_logs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT NOT NULL,
            recognized_text TEXT,
            detected_command TEXT,
            similarity REAL,
            matched_phrase TEXT,
            match_type TEXT,
            threshold REAL,
            margin REAL,
            command_accepted INTEGER DEFAULT 0
        )
        """

        with self.get_connection() as connection:
            connection.execute(events_query)
            connection.execute(voice_evaluation_query)
            connection.execute(voice_command_query)

        print("SmartBin database initialized successfully.")

    # =================================================
    # SMARTBIN EVENT METHODS
    # =================================================

    def log_event(
        self,
        waste_class=None,
        confidence=None,
        distance_cm=None,
        proximity=None,
        bin_full=False,
        decision="UNKNOWN",
        reason=None,
        lid_status=None
    ):

        timestamp = datetime.now().isoformat(timespec="seconds")

        query = """
        INSERT INTO events (
            timestamp, waste_class, confidence, distance_cm,
            proximity, bin_full, decision, reason, lid_status
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """

        values = (
            timestamp,
            waste_class,
            confidence,
            distance_cm,
            proximity,
            int(bool(bin_full)),
            decision,
            reason,
            lid_status
        )

        with self.get_connection() as connection:
            cursor = connection.execute(query, values)
            event_id = cursor.lastrowid

        print(f"Event saved successfully. ID: {event_id}")
        return event_id

    def get_recent_events(self, limit=20):

        query = """
        SELECT * FROM events
        ORDER BY id DESC
        LIMIT ?
        """

        with self.get_connection() as connection:
            rows = connection.execute(query, (limit,)).fetchall()

        return [dict(row) for row in rows]

    def get_total_events(self):

        query = "SELECT COUNT(*) FROM events"

        with self.get_connection() as connection:
            result = connection.execute(query).fetchone()

        return result[0]

    def get_waste_summary(self):

        query = """
        SELECT waste_class, COUNT(*) AS total
        FROM events
        WHERE waste_class IS NOT NULL
        GROUP BY waste_class
        ORDER BY total DESC
        """

        with self.get_connection() as connection:
            rows = connection.execute(query).fetchall()

        return [dict(row) for row in rows]

    def get_daily_summary(self):

        query = """
        SELECT DATE(timestamp) AS date, COUNT(*) AS total
        FROM events
        GROUP BY DATE(timestamp)
        ORDER BY date ASC
        """

        with self.get_connection() as connection:
            rows = connection.execute(query).fetchall()

        return [dict(row) for row in rows]

    # =================================================
    # WER EVALUATION METHODS
    # =================================================

    def log_voice_evaluation(
        self,
        audio_file,
        model,
        reference_text,
        recognized_text,
        substitutions,
        deletions,
        insertions,
        reference_words,
        wer,
        transcription_time=None
    ):

        timestamp = datetime.now().isoformat(timespec="seconds")

        query = """
        INSERT INTO voice_evaluations (
            timestamp, audio_file, model, reference_text,
            recognized_text, substitutions, deletions,
            insertions, reference_words, wer, transcription_time
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """

        values = (
            timestamp,
            audio_file,
            model,
            reference_text,
            recognized_text,
            substitutions,
            deletions,
            insertions,
            reference_words,
            wer,
            transcription_time
        )

        with self.get_connection() as connection:
            cursor = connection.execute(query, values)
            evaluation_id = cursor.lastrowid

        print(f"Voice evaluation saved. ID: {evaluation_id}")
        return evaluation_id

    def get_voice_evaluations(self, limit=None):

        query = """
        SELECT * FROM voice_evaluations
        ORDER BY id DESC
        """

        if limit is not None:
            query += " LIMIT ?"
            params = (limit,)
        else:
            params = ()

        with self.get_connection() as connection:
            rows = connection.execute(query, params).fetchall()

        return [dict(row) for row in rows]

    def get_voice_evaluation_summary(self):

        query = """
        SELECT
            model,
            COUNT(*) AS total_recordings,
            AVG(wer) AS average_wer,
            SUM(substitutions) AS total_substitutions,
            SUM(deletions) AS total_deletions,
            SUM(insertions) AS total_insertions,
            AVG(transcription_time) AS average_transcription_time
        FROM voice_evaluations
        GROUP BY model
        """

        with self.get_connection() as connection:
            rows = connection.execute(query).fetchall()

        return [dict(row) for row in rows]

    # =================================================
    # VOICE COMMAND LOGGING METHODS
    # =================================================

    def log_voice_command(
        self,
        recognized_text,
        detected_command,
        similarity=None,
        matched_phrase=None,
        match_type=None,
        threshold=None,
        margin=None,
        command_accepted=False
    ):

        timestamp = datetime.now().isoformat(timespec="seconds")

        query = """
        INSERT INTO voice_command_logs (
            timestamp,
            recognized_text,
            detected_command,
            similarity,
            matched_phrase,
            match_type,
            threshold,
            margin,
            command_accepted
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """

        values = (
            timestamp,
            recognized_text,
            detected_command,
            similarity,
            matched_phrase,
            match_type,
            threshold,
            margin,
            int(bool(command_accepted))
        )

        with self.get_connection() as connection:
            cursor = connection.execute(query, values)
            log_id = cursor.lastrowid

        print(f"Voice command log saved. ID: {log_id}")
        return log_id

    def get_voice_command_logs(self, limit=None):

        query = """
        SELECT * FROM voice_command_logs
        ORDER BY id DESC
        """

        if limit is not None:
            query += " LIMIT ?"
            params = (limit,)
        else:
            params = ()

        with self.get_connection() as connection:
            rows = connection.execute(query, params).fetchall()

        return [dict(row) for row in rows]

    def get_voice_command_summary(self):

        query = """
        SELECT
            COUNT(*) AS total_commands,
            SUM(command_accepted) AS accepted_commands,
            AVG(similarity) AS average_similarity,
            AVG(command_accepted) * 100 AS acceptance_rate
        FROM voice_command_logs
        """

        with self.get_connection() as connection:
            row = connection.execute(query).fetchone()

        return dict(row) if row else {}

    def close(self):
        pass
