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
                "polarity": None,
                "subjectivity": None,
                "confidence": None
            }

        self._load_model()

        if self._classifier is not None:
            try:
                result = self._classifier(text, truncation=True)[0]
                label = result["label"].strip().lower().replace(" ", "_")
                confidence = float(result["score"])

                if "very_positive" in label or label == "positive":
                    sentiment = "Positive"
                elif "very_negative" in label or label == "negative":
                    sentiment = "Negative"
                elif "neutral" in label:
                    sentiment = "Neutral"
                else:
                    raise ValueError(f"Unexpected model label: {label}")

                return {
                    "sentiment": sentiment,
                    "polarity": None,
                    "subjectivity": None,
                    "confidence": confidence
                }

            except Exception as error:
                print(f"Multilingual analysis failed: {error}")

        # TextBlob fallback: retain its sentiment classification, but do
        # not present its polarity or subjectivity as multilingual measures.
        result = TextBlob(text).sentiment
        if result.polarity > 0.1:
            sentiment = "Positive"
        elif result.polarity < -0.1:
            sentiment = "Negative"
        else:
            sentiment = "Neutral"

        return {
            "sentiment": sentiment,
            "polarity": None,
            "subjectivity": None,
            "confidence": None
        }
