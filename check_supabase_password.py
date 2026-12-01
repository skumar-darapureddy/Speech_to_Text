import getpass
import streamlit as st

stored = st.secrets["supabase"]["password"]
entered = getpass.getpass("Enter the same database password used in the successful test: ")

print("Password matches secrets.toml:", stored == entered)
