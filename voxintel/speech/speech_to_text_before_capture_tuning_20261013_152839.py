import speech_recognition as sr
import re


class SpeechToText:

    def __init__(self):

        self.recognizer = sr.Recognizer()

        # Speech recognition settings
        self.recognizer.energy_threshold = 300
        self.recognizer.dynamic_energy_threshold = True
        self.recognizer.pause_threshold = 0.8

    def listen(self):

        with sr.Microphone() as source:

            print("Listening...")

            self.recognizer.adjust_for_ambient_noise(
                source,
                duration=1
            )

            audio = self.recognizer.listen(source)

        return audio

    def transcribe(self, audio):

        try:

            text = self.recognizer.recognize_google(
                audio,
                language="en-IN"
            )

            if text and text.strip():
                text = text.strip()

                # Normalize common project-name transcription variants.
                text = re.sub(
                    r"\bvox[\s-]?intel\b",
                    "VOXINTEL",
                    text,
                    flags=re.IGNORECASE
                )
                text = re.sub(
                    r"\bwalk sentence(?=\s+(?:speech recognition|multilingual|project|dashboard|engine))",
                    "VOXINTEL",
                    text,
                    flags=re.IGNORECASE
                )
                # Fix common recognition variants before the phrase "speech recognition system".
                text = re.sub(
                    r"\b(?:works?\s+in|walks?\s+in|work\s+sin)\s+(?:the\s+)?(?=speech recognition system\b)",
                    "VOXINTEL ",
                    text,
                    flags=re.IGNORECASE
                )
                # Normalize the observed 'work simple' brand-name error.
                text = re.sub(
                    r"\bwork\s+simple(?=\s+speech recognition system\b)",
                    "VOXINTEL",
                    text,
                    flags=re.IGNORECASE
                )

                return text

            return None

        except sr.UnknownValueError:

            print(
                "⚠️ Could not understand the audio."
            )

            return None

        except sr.RequestError as error:

            print(
                f"⚠️ Speech recognition service error: {error}"
            )

            return None

        except Exception as error:

            print(
                f"⚠️ Unexpected speech recognition error: {error}"
            )

            return None


if __name__ == "__main__":

    stt = SpeechToText()

    audio = stt.listen()

    text = stt.transcribe(audio)

    print("\nVOXINTEL Transcript:")

    if text:

        print(text)

    else:

        print("No valid transcript generated.")