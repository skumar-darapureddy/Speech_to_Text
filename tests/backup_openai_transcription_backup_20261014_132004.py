"""Manual OpenAI transcription smoke test.

Safe to import during unittest discovery.
"""

import os
import sys


def main():
    project_root = os.path.dirname(
        os.path.dirname(os.path.abspath(__file__))
    )

    if project_root not in sys.path:
        sys.path.insert(0, project_root)

    # Import only when the script is explicitly executed.
    from modules.speech_engine import SpeechEngine

    audio_path = input("Enter audio file path: ").strip()

    if not audio_path:
        print("No audio file path provided.")
        return

    if not os.path.isfile(audio_path):
        print(f"Audio file not found: {audio_path}")
        return

    engine = SpeechEngine()

    with open(audio_path, "rb") as audio_file:
        text = engine.transcribe(audio_file)

    print("\\n===== TRANSCRIPTION =====")
    print(text)


if __name__ == "__main__":
    main()
