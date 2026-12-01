import sqlite3
import getpass
import psycopg

SQLITE_FILE = "voxintel.db"

COLUMNS = """
    id, timestamp, transcript, language, speaker, events,
    sentiment, polarity, subjectivity, confidence,
    reviewed_sentiment, review_notes, reviewed_at
"""

INSERT_SQL = """
    INSERT INTO public.conversations (
        id, timestamp, transcript, language, speaker, events,
        sentiment, polarity, subjectivity, confidence,
        reviewed_sentiment, review_notes, reviewed_at
    )
    VALUES (
        %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s
    )
    ON CONFLICT (id) DO NOTHING
"""

def main():
    print("Reading local SQLite database...")

    with sqlite3.connect(SQLITE_FILE) as local:
        rows = local.execute(
            f"SELECT {COLUMNS} FROM conversations ORDER BY id"
        ).fetchall()

    print(f"Local conversations found: {len(rows)}")

    if len(rows) != 13:
        raise RuntimeError(
            f"Expected 13 conversations, but found {len(rows)}. "
            "Migration stopped without changing Supabase."
        )

    password = getpass.getpass("Enter your Supabase database password: ")

    print("Connecting to Supabase...")

    with psycopg.connect(
        host="aws-0-ap-south-1.pooler.supabase.com",
        port=6543,
        dbname="postgres",
        user="postgres.plvdwhsonexbaihlvxxo",
        password=password,
        sslmode="require",
        prepare_threshold=None
    ) as cloud:

        with cloud.cursor() as cursor:
            cursor.executemany(INSERT_SQL, rows)

            cursor.execute("""
                SELECT setval(
                    pg_get_serial_sequence('public.conversations', 'id'),
                    COALESCE(MAX(id), 1),
                    MAX(id) IS NOT NULL
                )
                FROM public.conversations
            """)

            cursor.execute("""
                SELECT COUNT(*), MIN(id), MAX(id)
                FROM public.conversations
            """)
            count, first_id, last_id = cursor.fetchone()

            cursor.execute("""
                SELECT COUNT(*)
                FROM public.conversations
                WHERE reviewed_sentiment IS NOT NULL
            """)
            reviewed_count = cursor.fetchone()[0]

    print("\nMIGRATION COMPLETED")
    print(f"Cloud conversation count: {count}")
    print(f"First conversation ID: {first_id}")
    print(f"Last conversation ID: {last_id}")
    print(f"Reviewed conversations: {reviewed_count}")

    if count < 13:
        raise RuntimeError("Verification failed: fewer than 13 cloud records.")

    print("\nYour local SQLite database was not modified.")

if __name__ == "__main__":
    main()
