from textblob import TextBlob
from transformers import pipeline


class SentimentAnalyzer:
    _shared_classifier = None
    _model_failed = False

    def __init__(self):
        self._classifier = None

    def _load_model(self):
        cls = type(self)

        if cls._shared_classifier is None and not cls._model_failed:
            try:
                cls._shared_classifier = pipeline(
                    "text-classification",
                    model="tabularisai/multilingual-sentiment-analysis"
                )
            except Exception as error:
                print(f"Multilingual model unavailable: {error}")
                cls._model_failed = True

        self._classifier = cls._shared_classifier

    def analyze(self, text):
        text = str(text).strip()

        if not text:
            return {
                "sentiment": "Neutral",
                "polarity": 0.0,
                "subjectivity": 0.0,
                "confidence": None
            }

        # Keep TextBlob subjectivity separate from model confidence.
        blob_result = TextBlob(text).sentiment

        self._load_model()

        if self._classifier is not None:
            try:
                prediction = self._classifier(
                    text, truncation=True
                )[0]

                label = (
                    str(prediction["label"])
                    .strip()
                    .lower()
                    .replace(" ", "_")
                    .replace("-", "_")
                )
                confidence = float(prediction["score"])

                if "very_positive" in label:
                    sentiment = "Positive"
                    polarity = confidence
                elif "positive" in label:
                    sentiment = "Positive"
                    polarity = confidence * 0.5
                elif "very_negative" in label:
                    sentiment = "Negative"
                    polarity = -confidence
                elif "negative" in label:
                    sentiment = "Negative"
                    polarity = -confidence * 0.5
                else:
                    sentiment = "Neutral"
                    polarity = 0.0

                return {
                    "sentiment": sentiment,
                    "polarity": float(polarity),
                    "subjectivity": float(blob_result.subjectivity),
                    "confidence": confidence
                }

            except Exception as error:
                print(f"Multilingual analysis failed: {error}")

        # Fallback if the multilingual model is unavailable.
        polarity = float(blob_result.polarity)
        subjectivity = float(blob_result.subjectivity)

        if polarity > 0.1:
            sentiment = "Positive"
        elif polarity < -0.1:
            sentiment = "Negative"
        else:
            sentiment = "Neutral"

        return {
            "sentiment": sentiment,
            "polarity": polarity,
            "subjectivity": subjectivity,
            "confidence": None
        }
