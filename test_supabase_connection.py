import getpass
import streamlit as st
import psycopg

config = st.secrets["supabase"]
password = getpass.getpass("Enter database password: ")

try:
    with psycopg.connect(
        host=config["host"],
        port=int(config["port"]),
        dbname=config["database"],
        user=config["user"],
        password=password,
        sslmode="require",
        prepare_threshold=None
    ) as conn:
        with conn.cursor() as cursor:
            cursor.execute(
                "SELECT COUNT(*) FROM public.conversations"
            )
            print("CONNECTION SUCCESSFUL")
            print("Cloud conversations:", cursor.fetchone()[0])

except Exception as error:
    print("CONNECTION FAILED:", type(error).__name__)
    print(str(error))
