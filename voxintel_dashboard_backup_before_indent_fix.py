from datetime import datetime
import streamlit as st
import sqlite3
import pandas as pd
import io
import ast

from voxintel.analytics.conversation_analytics import ConversationAnalytics
from voxintel.knowledge_graph.knowledge_graph import KnowledgeGraph
from voxintel.intelligence.speaker_detection import SpeakerDetector
from voxintel.language.language_detection import LanguageDetector
from voxintel.intelligence.event_extraction import EventExtractor
from voxintel.memory.conversation_memory import ConversationMemory
from voxintel.database.conversation_database import ConversationDatabase

from data_science.eda import EDAAnalyzer
from data_science.statistics import StatisticsAnalyzer
from data_science.visualization import VisualizationEngine
from data_science.ml_models import MLAnalyzer

from nlp.text_analysis import TextAnalyzer
from nlp.sentiment import SentimentAnalyzer
from nlp.advanced_nlp import AdvancedNLP

from business.business_analytics import BusinessAnalytics
from business.customer_segmentation import CustomerSegmentation
from business.fraud_detection import FraudDetector
from business.sales_forecasting import SalesForecaster


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="VOXINTEL",
    page_icon="🎙️",
    layout="wide",
    initial_sidebar_state="expanded"
)

DB_PATH = "voxintel.db"


# ============================================================
# CUSTOM CSS
# ============================================================

st.markdown(
    """
    <style>

    .main-title {
        font-size: 46px;
        font-weight: 800;
        letter-spacing: -1px;
        margin-bottom: 4px;
    }

    .subtitle {
        font-size: 18px;
        opacity: 0.72;
        margin-bottom: 28px;
    }

    div[data-testid="stMetric"] {
        border-radius: 16px;
        padding: 18px 20px;
        border: 1px solid rgba(128,128,128,0.18);
        box-shadow: 0 4px 14px rgba(0,0,0,0.06);
    }

    div[data-testid="stMetricValue"] {
        font-size: 30px;
        font-weight: 750;
    }

    div[data-testid="stMetricLabel"] {
        font-size: 14px;
        font-weight: 600;
        opacity: 0.78;
    }

    .stButton > button {
        border-radius: 10px;
        font-weight: 650;
        padding: 8px 18px;
    }

    [data-testid="stSidebar"] {
        border-right: 1px solid rgba(128,128,128,0.18);
    }

    .stDataFrame {
        border-radius: 12px;
        overflow: hidden;
    }

    div[data-testid="stExpander"] {
        border-radius: 12px;
    }

    </style>
    """,
    unsafe_allow_html=True
)

# ============================================================
# DATABASE FUNCTIONS
# ============================================================

def load_conversations():
    try:
        conn = sqlite3.connect(DB_PATH)

        query = """
        SELECT
            id,
            timestamp,
            transcript,
            language,
            speaker,
            events,
            sentiment,
            polarity,
            subjectivity,
            confidence
        FROM conversations
        ORDER BY id DESC
        """

        df = pd.read_sql_query(query, conn)
        conn.close()
        return df

    except Exception as e:
        st.error(f"Database error: {e}")

        return pd.DataFrame(
            columns=[
                "id",
                "timestamp",
                "transcript",
                "language",
                "speaker",
                "events",
                "sentiment",
                "polarity",
                "subjectivity",
                "confidence"
            ]
        )


def parse_events(value):
    if not value:
        return []

    try:
        events = ast.literal_eval(str(value))
        if isinstance(events, list):
            return events
        return []
    except Exception:
        return []


def event_counts(df):
    counter = {}

    if df.empty:
        return counter

    for value in df["events"]:
        for event in parse_events(value):
            if isinstance(event, dict):
                event_type = event.get("type", "Unknown")
            else:
                event_type = str(event)

            counter[event_type] = counter.get(event_type, 0) + 1

    return counter


# ============================================================
# INITIALIZE COMPONENTS
# ============================================================

df = load_conversations()

analytics = ConversationAnalytics()
graph = KnowledgeGraph()
speaker_detector = SpeakerDetector()
language_detector = LanguageDetector()
event_extractor = EventExtractor()
memory = ConversationMemory()
database = ConversationDatabase()


# ============================================================
# HEADER
# ============================================================

st.markdown(
    '<div class="main-title">🎙️ VOXINTEL</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'AI-Powered Multilingual Conversation & '
    'Customer Intelligence Platform'
    '</div>',
    unsafe_allow_html=True
)


# ============================================================
# SIDEBAR
# ============================================================

st.sidebar.title(
    "🎙️ VOXINTEL"
)

st.sidebar.markdown(
    "### AI + Data Science Platform"
)

st.sidebar.markdown("---")

page = st.sidebar.radio(
    "Navigation",
    [
        "📊 Dashboard",
        "🎙️ Speech-to-Text",
        "🧠 Conversation Intelligence",
        "😊 Sentiment & NLP",
        "👥 Customer Segmentation",
        "🚨 Fraud Detection",
        "📈 Sales Forecasting",
        "📊 Business Analytics",
        "🔬 EDA & Statistics",
        "🤖 Machine Learning",
        "🕸️ Knowledge Graph",
        "💾 Conversation Database",
        "📈 Analytics"
    ]
)

st.sidebar.markdown("---")

st.sidebar.success(
    "🟢 System Online"
)

st.sidebar.metric(
    "Conversations",
    len(df)
)

total_words_sidebar = (
    sum(
        len(str(x).split())
        for x in df["transcript"]
    )
    if not df.empty
    else 0
)

st.sidebar.metric(
    "Total Words",
    total_words_sidebar
)

st.sidebar.markdown("---")

st.sidebar.caption(
    "Speech → NLP → Intelligence → "
    "Data Science → Business Insights"
)


# ============================================================
# DASHBOARD
# ============================================================

if page == "📊 Dashboard":

    st.header(
        "📊 VOXINTEL Dashboard"
    )

    total_conversations = len(df)

    if not df.empty:

        total_words = sum(
            len(str(text).split())
            for text in df["transcript"]
        )

        average_words = (
            total_words / total_conversations
            if total_conversations
            else 0
        )

        total_speakers = (
            df["speaker"]
            .dropna()
            .nunique()
        )

        total_languages = (
            df["language"]
            .dropna()
            .nunique()
        )

        total_events = sum(
            event_counts(df).values()
        )

    else:

        total_words = 0
        average_words = 0
        total_speakers = 0
        total_languages = 0
        total_events = 0


    # ========================================================
    # KPI ROW 1
    # ========================================================

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "💬 Conversations",
        total_conversations
    )

    col2.metric(
        "📝 Total Words",
        total_words
    )

    col3.metric(
        "👤 Speakers",
        total_speakers
    )

    col4.metric(
        "🌐 Languages",
        total_languages
    )


    # ========================================================
    # KPI ROW 2
    # ========================================================

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "📊 Average Words",
        round(
            average_words,
            2
        )
    )

    col2.metric(
        "🧠 Total Events",
        total_events
    )

    col3.metric(
        "💾 Database Rows",
        len(df)
    )

    col4.metric(
        "🟢 System",
        "Online"
    )

    st.markdown("---")


    if not df.empty:

        # ====================================================
        # LANGUAGE + SPEAKER
        # ====================================================

        col1, col2 = st.columns(2)

        with col1:

            st.subheader(
                "🌐 Language Distribution"
            )

            language_distribution = (
                df["language"]
                .fillna("Unknown")
                .value_counts()
            )

            st.bar_chart(
                language_distribution
            )


        with col2:

            st.subheader(
                "👤 Speaker Activity"
            )

            speaker_distribution = (
                df["speaker"]
                .fillna("Unknown")
                .value_counts()
            )

            st.bar_chart(
                speaker_distribution
            )


        # ====================================================
        # EVENT STATISTICS
        # ====================================================

        st.subheader(
            "🧠 Event Statistics"
        )

        counts = event_counts(
            df
        )

        if counts:

            event_df = pd.DataFrame(
                list(counts.items()),
                columns=[
                    "Event",
                    "Count"
                ]
            )

            st.bar_chart(
                event_df.set_index(
                    "Event"
                )
            )

        else:

            st.info(
                "No events detected yet."
            )


        # ====================================================
        # CONVERSATION TREND
        # ====================================================

        st.subheader(
            "📈 Conversation Trend"
        )

        trend_df = df.copy()

        if "timestamp" in trend_df.columns:

            trend_df["timestamp"] = pd.to_datetime(
                trend_df["timestamp"],
                errors="coerce"
            )

            trend_df = trend_df.dropna(
                subset=["timestamp"]
            )

            if not trend_df.empty:

                daily_trend = (
                    trend_df
                    .assign(
                        Date=trend_df[
                            "timestamp"
                        ].dt.date
                    )
                    .groupby("Date")
                    .size()
                    .rename(
                        "Conversations"
                    )
                )

                daily_trend = (
                    daily_trend
                    .sort_index()
                )

                if not daily_trend.empty:

                    daily_trend.index = (
                        pd.to_datetime(
                            daily_trend.index
                        ).strftime(
                            "%d %b"
                        )
                    )

                    st.line_chart(
                        daily_trend,
                        height=300
                    )

                else:

                    st.info(
                        "Not enough timestamp data "
                        "for a trend chart."
                    )

            else:

                st.info(
                    "Not enough timestamp data "
                    "for a trend chart."
                )

        else:

            st.info(
                "Timestamp data is not available."
            )


        # ====================================================
        # RECENT CONVERSATIONS
        # ====================================================

        st.subheader(
            "🕒 Recent Conversations"
        )

        recent = df.head(10)[
            [
                "id",
                "timestamp",
                "transcript",
                "language",
                "speaker",
                "sentiment",
                "confidence",
            ]
        ].copy()

        confidence_values = pd.to_numeric(
            recent["confidence"], errors="coerce"
        )
        recent["Confidence Status"] = confidence_values.map(
            lambda value: "\U0001F534 LOW - REVIEW"
            if pd.notna(value) and value < 0.60
            else "\U0001F7E1 MODERATE"
            if pd.notna(value) and value < 0.75
            else "\U0001F7E2 HIGH"
            if pd.notna(value)
            else "N/A"
        )

        recent["confidence"] = confidence_values.map(
            lambda value: f"{value:.1%}"
            if pd.notna(value) else "N/A"
        )

        recent = recent.rename(
            columns={
                "sentiment": "Sentiment",
                "confidence": "Model Confidence",
            }
        )

        confidence_filter = st.selectbox(
            "Filter conversations by confidence",
            [
                "All conversations",
                "Low confidence only",
                "Moderate confidence only",
                "High confidence only",
                "Missing confidence"
            ],
            key="voxintel_recent_confidence_filter"
        )

        if confidence_filter == "Low confidence only":
            recent = recent[
                recent["Confidence Status"].str.contains("LOW", na=False)
            ]
        elif confidence_filter == "Moderate confidence only":
            recent = recent[
                recent["Confidence Status"].str.contains("MODERATE", na=False)
            ]
        elif confidence_filter == "High confidence only":
            recent = recent[
                recent["Confidence Status"].str.contains("HIGH", na=False)
            ]
        elif confidence_filter == "Missing confidence":
            recent = recent[
                recent["Confidence Status"] == "N/A"
            ]

        st.caption("The filter applies to the latest 10 conversations.")

        st.dataframe(
            recent,
            width="stretch",
            hide_index=True
        )


        # ====================================================
        # HUMAN REVIEW PANEL
        # ====================================================

        st.markdown("---")
        st.subheader("Human Review")
        st.caption(
            "Review AI sentiment predictions. Your reviewed label is saved "
            "separately from the original model prediction."
        )

        review_conn = sqlite3.connect(DB_PATH)
        try:
            review_cursor = review_conn.cursor()
            review_cursor.execute("PRAGMA table_info(conversations)")
            review_columns = [
                item[1] for item in review_cursor.fetchall()
            ]

            for review_col, review_type in [
                ("reviewed_sentiment", "TEXT"),
                ("review_notes", "TEXT"),
                ("reviewed_at", "TEXT"),
            ]:
                if review_col not in review_columns:
                    review_cursor.execute(
                        f"ALTER TABLE conversations "
                        f"ADD COLUMN {review_col} {review_type}"
                    )

            review_conn.commit()

            review_df = pd.read_sql_query(
                """
                SELECT
                    id,
                    timestamp,
                    transcript,
                    language,
                    speaker,
                    sentiment,
                    confidence,
                    reviewed_sentiment,
                    review_notes,
                    reviewed_at
                FROM conversations
                ORDER BY id DESC
                """,
                review_conn
            )
        finally:
            review_conn.close()

        # HUMAN REVIEW SUMMARY
        st.markdown("### Human Review Summary")

        valid_labels = ["Positive", "Neutral", "Negative"]
        reviewed_rows = review_df[
            review_df["reviewed_sentiment"].isin(valid_labels)
        ]

        total_count = len(review_df)
        reviewed_count = len(reviewed_rows)
        remaining_count = total_count - reviewed_count
        agreement_count = int(
            (
                reviewed_rows["sentiment"]
                == reviewed_rows["reviewed_sentiment"]
            ).sum()
        )
        agreement_rate = (
            agreement_count / reviewed_count
            if reviewed_count else None
        )

        summary1, summary2, summary3, summary4 = st.columns(4)
        summary1.metric("Total Conversations", total_count)
        summary2.metric("Reviewed", reviewed_count)
        summary3.metric("Remaining", remaining_count)
        summary4.metric(
            "AI-Human Agreement",
            f"{agreement_rate:.1%}" if agreement_rate is not None else "N/A",
            delta=(
                f"{agreement_count} of {reviewed_count} reviewed"
                if reviewed_count else None
            )
        )

        st.caption(
            "Agreement is calculated only on reviewed conversations. "
            "It is not a definitive measure of model accuracy."
        )

        # SENTIMENT MODEL EVALUATION
        st.markdown("---")
        st.subheader("Sentiment Model Evaluation")
        st.caption(
            "Compare the original AI predictions with your human-reviewed labels."
        )

        evaluation_labels = ["Positive", "Neutral", "Negative"]
        evaluated = review_df[
            review_df["reviewed_sentiment"].isin(evaluation_labels)
            & review_df["sentiment"].isin(evaluation_labels)
        ].copy()

        if evaluated.empty:
            st.info("Save human reviews to evaluate sentiment predictions.")
        else:
            total_evaluated = len(evaluated)
            matching = int(
                (
                    evaluated["sentiment"]
                    == evaluated["reviewed_sentiment"]
                ).sum()
            )
            agreement_rate = matching / total_evaluated

            eval_col1, eval_col2, eval_col3 = st.columns(3)
            eval_col1.metric("Reviewed examples", total_evaluated)
            eval_col2.metric(
                "Matching predictions",
                f"{matching} / {total_evaluated}"
            )
            eval_col3.metric(
                "AI-Human Agreement",
                f"{agreement_rate:.1%}"
            )

            # Rows are human-reviewed labels; columns are AI predictions.
            confusion = pd.DataFrame(
                0,
                index=evaluation_labels,
                columns=evaluation_labels
            )

            for _, evaluation_row in evaluated.iterrows():
                human_label = evaluation_row["reviewed_sentiment"]
                ai_label = evaluation_row["sentiment"]
                confusion.loc[human_label, ai_label] += 1

            confusion.index.name = "Human-reviewed label"
            confusion.columns.name = "AI prediction"

            st.markdown("#### Confusion Matrix")
            st.dataframe(confusion, width="stretch")

            # PER-CLASS METRICS PANEL
            st.markdown("#### Per-class metrics")

            metric_rows = []

            for label in evaluation_labels:
                tp = int(confusion.loc[label, label])
                predicted_count = int(confusion[label].sum())
                support = int(confusion.loc[label].sum())

                precision = (
                    tp / predicted_count if predicted_count else None
                )

                if support == 0:
                    recall = None
                    f1 = None
                else:
                    recall = tp / support
                    if precision is None:
                        f1 = 0.0
                    elif precision + recall == 0:
                        f1 = 0.0
                    else:
                        f1 = (
                            2 * precision * recall
                            / (precision + recall)
                        )

                metric_rows.append({
                    "Sentiment": label,
                    "Precision": (
                        f"{precision:.1%}"
                        if precision is not None else "N/A"
                    ),
                    "Recall": (
                        f"{recall:.1%}"
                        if recall is not None else "N/A"
                    ),
                    "F1-score": (
                        f"{f1:.1%}"
                        if f1 is not None else "N/A"
                    ),
                    "Human-label support": support
                })

            st.dataframe(
                pd.DataFrame(metric_rows),
                width="stretch",
                hide_index=True
            )

            unsupported_labels = [
                row["Sentiment"]
                for row in metric_rows
                if row["Human-label support"] == 0
            ]

            if unsupported_labels:
                st.warning(
                    "No human-reviewed examples for: "
                    + ", ".join(unsupported_labels)
                    + ". Recall and F1-score are shown as N/A."
                )

            st.caption(
                "Metrics use human-reviewed sentiment as the reference. "
                "Results are preliminary and depend on the quality "
                "and balance of the reviewed examples."
            )

            mismatch_columns = [
                "id", "transcript", "sentiment",
                "reviewed_sentiment", "confidence"
            ]
            disagreements = evaluated.loc[
                evaluated["sentiment"] != evaluated["reviewed_sentiment"],
                mismatch_columns
            ].copy()

            disagreements["confidence"] = pd.to_numeric(
                disagreements["confidence"], errors="coerce"
            ).map(
                lambda value: f"{value:.1%}"
                if pd.notna(value) else "N/A"
            )

            disagreements = disagreements.rename(
                columns={
                    "id": "Conversation ID",
                    "transcript": "Transcript",
                    "sentiment": "AI prediction",
                    "reviewed_sentiment": "Human review",
                    "confidence": "Model confidence"
                }
            )

            st.markdown("#### Predictions That Disagree")
            if not disagreements.empty:
                st.dataframe(
                    disagreements,
                    width="stretch",
                    hide_index=True
                )
            else:
                st.success("All reviewed labels match the AI predictions.")

            st.caption(
                "Agreement measures matches on the reviewed examples. "
                "It is not a definitive model-accuracy estimate. "
                "Results depend on the quality of the transcripts and reviews."
            )

        if not review_df.empty:
            review_ids = [
                int(value) for value in review_df["id"].tolist()
            ]

            selected_review_id = st.selectbox(
                "Select conversation ID to review",
                review_ids,
                key="voxintel_human_review_id"
            )

            review_row = review_df.loc[
                review_df["id"] == selected_review_id
            ].iloc[0]

            st.markdown("**Conversation transcript**")
            st.write(str(review_row["transcript"]))

            model_sentiment = review_row["sentiment"]
            model_sentiment = (
                str(model_sentiment)
                if pd.notna(model_sentiment) else "N/A"
            )

            model_confidence = review_row["confidence"]
            confidence_display = (
                f"{float(model_confidence):.1%}"
                if pd.notna(model_confidence) else "N/A"
            )

            info1, info2 = st.columns(2)
            info1.metric("Original AI prediction", model_sentiment)
            info2.metric("Model confidence", confidence_display)

            review_choices = [
                "Not reviewed", "Positive", "Neutral", "Negative"
            ]

            stored_review = review_row["reviewed_sentiment"]
            stored_review = (
                str(stored_review)
                if pd.notna(stored_review) else "Not reviewed"
            )

            if stored_review not in review_choices:
                stored_review = "Not reviewed"

            reviewed_label = st.selectbox(
                "Your reviewed sentiment",
                review_choices,
                index=review_choices.index(stored_review),
                key=f"voxintel_review_label_{selected_review_id}"
            )

            stored_notes = review_row["review_notes"]
            stored_notes = (
                str(stored_notes) if pd.notna(stored_notes) else ""
            )

            review_notes = st.text_area(
                "Review notes (optional)",
                value=stored_notes,
                key=f"voxintel_review_notes_{selected_review_id}",
                height=90
            )

            if st.button(
                "Save Human Review",
                key=f"voxintel_save_review_{selected_review_id}"
            ):
                if reviewed_label == "Not reviewed":
                    st.warning(
                        "Choose Positive, Neutral, or Negative before saving."
                    )
                else:
                    save_conn = sqlite3.connect(DB_PATH)
                    try:
                        save_conn.execute(
                            """
                            UPDATE conversations
                            SET reviewed_sentiment = ?,
                                review_notes = ?,
                                reviewed_at = ?
                            WHERE id = ?
                            """,
                            (
                                reviewed_label,
                                review_notes.strip(),
                                datetime.now().isoformat(),
                                selected_review_id
                            )
                        )
                        save_conn.commit()
                    finally:
                        save_conn.close()

                    st.success(
                        f"Review saved for conversation ID "
                        f"{selected_review_id}. The original AI prediction "
                        "has been preserved."
                    )
                    st.rerun()
        else:
            st.info("No conversations are available for review.")




    else:

        st.info(
            "No conversations stored yet. "
            "Use Speech-to-Text to create your "
            "first conversation."
        )


    # ========================================================
    # ADVANCED INTELLIGENCE INSIGHTS
    # ========================================================

    st.markdown("---")

    st.subheader(
        "🧠 Advanced Intelligence Insights"
    )

    # ========================================================
    # SENTIMENT OVERVIEW
    # ========================================================

    st.markdown("### 😊 Sentiment Overview")

    if not df.empty and all(
        column in df.columns
        for column in ["sentiment", "polarity", "subjectivity", "confidence"]
    ):
        sentiment_df = df[
            ["sentiment", "polarity", "subjectivity", "confidence"]
        ].copy()

        sentiment_df = sentiment_df.dropna(
            subset=["sentiment"]
        )

        if not sentiment_df.empty:
            sentiment_counts = (
                sentiment_df["sentiment"]
                .value_counts()
                .reindex(
                    ["Positive", "Neutral", "Negative"],
                    fill_value=0
                )
            )

            polarity_mean = pd.to_numeric(
                sentiment_df["polarity"], errors="coerce"
            ).mean()
            subjectivity_mean = pd.to_numeric(
                sentiment_df["subjectivity"], errors="coerce"
            ).mean()

            col1, col2, col3, col4, col5, col6 = st.columns(6)

            col1.metric(
                "😊 Positive",
                int(sentiment_counts["Positive"])
            )
            col2.metric(
                "😐 Neutral",
                int(sentiment_counts["Neutral"])
            )
            col3.metric(
                "😞 Negative",
                int(sentiment_counts["Negative"])
            )
            col4.metric(
                "📊 Avg. Polarity",
                f"{polarity_mean:.2f}" if pd.notna(polarity_mean) else "N/A"
            )
            col5.metric(
                "💬 Avg. Subjectivity",
                f"{subjectivity_mean:.2f}" if pd.notna(subjectivity_mean) else "N/A"
            )

            confidence_values = pd.to_numeric(
                sentiment_df["confidence"], errors="coerce"
            )
            avg_confidence = confidence_values.mean()
            col6.metric(
                "Avg. Confidence",
                f"{avg_confidence:.1%}"
                if pd.notna(avg_confidence) else "N/A"
            )

            st.bar_chart(sentiment_counts)

            st.caption(
                "Sentiment Overview uses the saved sentiment results "
                "from the VOXINTEL conversation database."
            )
        else:
            st.info("No saved sentiment results are available yet.")
    else:
        st.info(
            "Sentiment columns are unavailable. Check the database query "
            "that loads conversations into the dashboard."
        )


    # ========================================================
    # LIVE SENTIMENT TEST PANEL
    # ========================================================

    st.markdown("### 🧪 Live Sentiment Test")
    st.caption("Analyze a sentence instantly without saving it to the conversation database.")

    example = st.selectbox(
        "Choose an example (optional):",
        [
            "Type your own sentence",
            "I am very happy with this excellent service!",
            "I hate this terrible service.",
            "The meeting is scheduled for tomorrow."
        ],
        key="voxintel_sentiment_example"
    )

    default_text = "" if example == "Type your own sentence" else example

    test_text = st.text_area(
        "Enter a sentence to analyze:",
        value=default_text,
        placeholder="Example: I am very happy with this service!",
        key="voxintel_sentiment_input",
        height=100
    )

    if st.button("🔍 Analyze Sentiment", key="voxintel_analyze_sentiment"):
        if not test_text.strip():
            st.warning("Please enter a sentence first.")
        else:
            try:
                test_result = SentimentAnalyzer().analyze(test_text.strip())

                sentiment = test_result["sentiment"]
                polarity = test_result.get("polarity")
                subjectivity = test_result.get("subjectivity")
                confidence = test_result.get("confidence")

                st.markdown("#### 📊 Analysis Result")

                result_col1, result_col2, result_col3, result_col4 = st.columns(4)

                with result_col1:
                    st.metric("Sentiment", sentiment)

                with result_col2:
                    st.metric("Polarity", f"{float(polarity):.2f}" if polarity is not None else "N/A")

                with result_col3:
                    st.metric("Subjectivity", f"{float(subjectivity):.2f}" if subjectivity is not None else "N/A")

                with result_col4:
                    st.metric(
                        "Model confidence",
                        f"{float(confidence):.1%}"
                        if confidence is not None else "N/A"
                    )

                if confidence is None:
                    st.warning(
                        "Model confidence is unavailable. "
                        "Please review this prediction manually."
                    )
                elif confidence < 0.60:
                    st.warning(
                        f"Low model confidence ({confidence:.1%}). "
                        "Treat this prediction as uncertain and review it manually."
                    )
                elif confidence < 0.75:
                    st.info(
                        f"Moderate model confidence ({confidence:.1%}). "
                        "Review this result before making important decisions."
                    )

                if sentiment.lower() == "positive":
                    st.success("😊 The sentence expresses positive sentiment.")
                elif sentiment.lower() == "negative":
                    st.error("😞 The sentence expresses negative sentiment.")
                else:
                    st.info("😐 The sentence expresses neutral sentiment.")

                st.caption(
                    "Polarity and subjectivity are shown only when supported. "
                    "Model confidence is a score, not a measured accuracy rate."
                )

            except Exception as error:
                st.error(f"Sentiment analysis failed: {error}")


    # ========================================================
    # CUSTOMER / SPEAKER INSIGHTS
    # ========================================================

    st.markdown(
        "### 👥 Customer & Speaker Insights"
    )

    col1, col2, col3 = st.columns(3)

    with col1:

        active_speakers = (
            df["speaker"].nunique()
            if not df.empty
            else 0
        )

        st.metric(
            "👤 Active Speakers",
            active_speakers
        )


    with col2:

        if (
            not df.empty
            and "speaker" in df.columns
            and not df["speaker"]
            .dropna()
            .empty
        ):

            top_speaker = (
                df["speaker"]
                .dropna()
                .value_counts()
                .index[0]
            )

        else:

            top_speaker = "N/A"

        st.metric(
            "🏆 Most Active Speaker",
            top_speaker
        )


    with col3:

        if not df.empty:

            avg_words = (
                df["transcript"]
                .fillna("")
                .astype(str)
                .str.split()
                .str.len()
                .mean()
            )

        else:

            avg_words = 0

        st.metric(
            "💬 Avg Words / Conversation",
            f"{avg_words:.1f}"
        )


    if not df.empty:

        speaker_counts = (
            df["speaker"]
            .fillna("Unknown")
            .value_counts()
        )

        st.bar_chart(
            speaker_counts
        )


    # ========================================================
    # AI / ML INSIGHTS
    # ========================================================

    st.markdown(
        "### 🤖 AI / ML Insights"
    )

    ai_col1, ai_col2, ai_col3 = (
        st.columns(3)
    )

    with ai_col1:

        st.info(
            "**🧠 NLP Intelligence**\n\n"
            "Multilingual text analysis, "
            "sentiment detection and "
            "conversation understanding."
        )


    with ai_col2:

        st.info(
            "**📊 Machine Learning**\n\n"
            "Classification, prediction, "
            "fraud detection and "
            "customer intelligence."
        )


    with ai_col3:

        st.info(
            "**🔮 Predictive Analytics**\n\n"
            "Sales forecasting, customer "
            "segmentation and business "
            "trend analysis."
        )


    # ========================================================
    # BUSINESS INTELLIGENCE SUMMARY
    # ========================================================

    st.markdown(
        "### 💼 Business Intelligence Summary"
    )

    bi1, bi2, bi3, bi4 = (
        st.columns(4)
    )

    with bi1:

        st.metric(
            "📞 Conversations",
            len(df)
        )


    with bi2:

        total_events_bi = (
            sum(
                event_counts(df).values()
            )
            if not df.empty
            else 0
        )

        st.metric(
            "⚡ Events Detected",
            total_events_bi
        )


    with bi3:

        languages_bi = (
            df["language"].nunique()
            if not df.empty
            else 0
        )

        st.metric(
            "🌐 Languages",
            languages_bi
        )


    with bi4:

        st.metric(
            "🗄️ Database Records",
            len(df)
        )


    st.success(
        "✅ VOXINTEL combines conversation "
        "intelligence, NLP, machine learning "
        "and business analytics in one platform."
    )


    # ========================================================
    # DATA SCIENCE PLATFORM
    # ========================================================

    st.markdown("---")

    st.subheader(
        "🚀 Data Science Platform"
    )

    cards = [

        (
            "😊 NLP",
            "Text analysis, keywords and sentiment"
        ),

        (
            "👥 Segmentation",
            "RFM customer intelligence"
        ),

        (
            "🚨 Fraud",
            "Machine-learning risk detection"
        ),

        (
            "📈 Forecasting",
            "Sales trend and prediction"
        ),

        (
            "🔬 EDA",
            "Data quality and statistics"
        ),

        (
            "🤖 ML",
            "Classification and regression"
        )

    ]

    cols = st.columns(3)

    for i, (title, description) in enumerate(
        cards
    ):

        with cols[i % 3]:

            st.info(
                f"**{title}**\n\n"
                f"{description}"
            )


# ============================================================
# SPEECH TO TEXT
# ============================================================

elif page == "🎙️ Speech-to-Text":

    st.header(
        "🎙️ Speech-to-Text"
    )

    st.write(
        "Record your voice and convert it "
        "into conversation intelligence."
    )

    try:

        import speech_recognition as sr
        from audiorecorder import audiorecorder

        audio = audiorecorder(
            "▶️ Start Recording",
            "⏹️ Stop Recording"
        )

        if len(audio) > 0:

            st.success(
                "✅ Audio recorded successfully!"
            )

            audio_preview = io.BytesIO()

            audio.export(
                audio_preview,
                format="wav"
            )

            audio_preview.seek(0)

            st.audio(
                audio_preview,
                format="audio/wav"
            )


            if st.button(
                "🔊 Convert Speech to Text",
                type="primary"
            ):

                recognizer = sr.Recognizer()

                wav_buffer = io.BytesIO()

                audio.export(
                    wav_buffer,
                    format="wav"
                )

                wav_buffer.seek(0)

                try:

                    with sr.AudioFile(
                        wav_buffer
                    ) as source:

                        audio_data = (
                            recognizer.record(
                                source
                            )
                        )

                    text_result = (
                        recognizer
                        .recognize_google(
                            audio_data
                        )
                        .strip()
                    )

                    if text_result:

                        st.success(
                            "✅ Speech recognized successfully!"
                        )

                        st.subheader(
                            "📄 Transcript"
                        )

                        st.text_area(
                            "Recognized Text",
                            text_result,
                            height=150
                        )

                        detected_language = (
                            language_detector
                            .detect_language(
                                text_result
                            )
                        )

                        detected_events = (
                            event_extractor
                            .extract_events(
                                text_result
                            )
                        )

                        col1, col2 = (
                            st.columns(2)
                        )

                        col1.metric(
                            "🌐 Language",
                            detected_language
                        )

                        col2.metric(
                            "🧠 Events",
                            len(detected_events)
                        )

                        if detected_events:

                            st.subheader(
                                "🧠 Detected Events"
                            )

                            for event in detected_events:

                                st.json(
                                    event
                                )

                        if st.button(
                            "💾 Save Conversation"
                        ):

                            speaker = (
                                speaker_detector
                                .assign_speaker(
                                    "voice_001"
                                )
                            )

                            memory.add_conversation(
                                speaker=speaker,
                                text=text_result,
                                language=detected_language,
                                events=detected_events
                            )

                            database.save_conversation(
                                transcript=text_result,
                                language=detected_language,
                                speaker=speaker,
                                events=detected_events
                            )

                            st.success(
                                "✅ Conversation saved successfully!"
                            )

                            st.rerun()

                except sr.UnknownValueError:

                    st.error(
                        "❌ Speech could not be understood."
                    )

                except sr.RequestError as e:

                    st.error(
                        f"❌ Speech recognition service error: {e}"
                    )

                except Exception as e:

                    st.error(
                        f"❌ Error: {e}"
                    )

    except ImportError:

        st.error(
            "Speech-to-Text dependencies are missing."
        )

        st.code(
            "pip install SpeechRecognition "
            "audio-recorder-streamlit"
        )
                    # GROUP ANALYSIS
                    st.divider()
                    st.subheader("Group Analysis")

                    categorical_columns = data.select_dtypes(
                        exclude="number"
                    ).columns.tolist()

                    if categorical_columns:
                        group_col = st.selectbox(
                            "Select category column",
                            categorical_columns,
                            key="business_group_category"
                        )

                        group_result = (
                            data.groupby(group_col, dropna=False)[value_col]
                            .agg(
                                Total="sum",
                                Average="mean",
                                Count="count"
                            )
                            .reset_index()
                        )

                        st.dataframe(
                            group_result,
                            width="stretch",
                            hide_index=True
                        )
                    else:
                        st.info("No categorical columns available.")

                    # CUSTOMER ANALYSIS
                    st.divider()
                    st.subheader("Customer Analysis")

                    customer_columns = [
                        col for col in data.columns
                        if col.lower().strip() in [
                            "customer",
                            "customer name",
                            "customer_id",
                            "customerid",
                            "client",
                            "client name"
                        ]
                    ]

                    if customer_columns:
                        customer_col = st.selectbox(
                            "Select customer column",
                            customer_columns,
                            key="business_customer_column"
                        )

                        customer_result = (
                            data.groupby(customer_col, dropna=False)[value_col]
                            .agg(
                                Total_Sales="sum",
                                Average_Sales="mean",
                                Transactions="count"
                            )
                            .reset_index()
                            .sort_values(
                                "Total_Sales",
                                ascending=False
                            )
                        )

                        st.dataframe(
                            customer_result,
                            width="stretch",
                            hide_index=True
                        )
                    else:
                        st.info("No customer column found.")

# ============================================================
# CONVERSATION INTELLIGENCE
# ============================================================

elif page == "🧠 Conversation Intelligence":

    st.header(
        "🧠 Conversation Intelligence"
    )

    st.write(
        "Analyze multilingual conversations using "
        "language detection, speaker identification "
        "and event extraction."
    )

    text_input = st.text_area(
        "Enter conversation text",
        height=180,
        placeholder=(
            "Example: We have a meeting tomorrow "
            "at 10 AM in Hyderabad. Please remind "
            "me to call Rahul."
        )
    )

    if st.button(
        "🔍 Analyze Conversation",
        type="primary"
    ):

        if not text_input.strip():

            st.warning(
                "Please enter some text."
            )

        else:

            language = (
                language_detector
                .detect_language(
                    text_input
                )
            )

            speaker = (
                speaker_detector
                .assign_speaker(
                    "voice_001"
                )
            )

            events = (
                event_extractor
                .extract_events(
                    text_input
                )
            )

            col1, col2, col3 = (
                st.columns(3)
            )

            col1.metric(
                "🌐 Language",
                language
            )

            col2.metric(
                "👤 Speaker",
                speaker
            )

            col3.metric(
                "🧠 Events",
                len(events)
            )

            st.subheader(
                "📄 Transcript"
            )

            st.write(
                text_input
            )

            st.subheader(
                "🧠 Extracted Events"
            )

            if events:

                for event in events:

                    st.json(
                        event
                    )

            else:

                st.info(
                    "No events detected."
                )


# ============================================================
# SENTIMENT & NLP
# ============================================================

elif page == "😊 Sentiment & NLP":

    st.header(
        "😊 Sentiment & NLP"
    )

    st.write(
        "Analyze conversation text using NLP, "
        "sentiment analysis, keywords and "
        "text statistics."
    )

    text = st.text_area(
        "Enter text for NLP analysis",
        height=180,
        placeholder=(
            "Example: The customer is very happy "
            "with our service."
        )
    )

    if st.button(
        "🧠 Run NLP Analysis",
        type="primary"
    ):

        if not text.strip():

            st.warning(
                "Please enter text."
            )

        else:

            analyzer = TextAnalyzer()
            sentiment = SentimentAnalyzer()
            advanced = AdvancedNLP()

            result = sentiment.analyze(
                text
            )

            stats = analyzer.statistics(
                text
            )

            keywords = analyzer.keywords(
                text,
                10
            )

            summary = advanced.text_summary(
                text
            )

            st.subheader(
                "😊 Sentiment"
            )

            c1, c2, c3 = st.columns(3)

            c1.metric(
                "Sentiment",
                result["sentiment"]
            )

            c2.metric(
                "Polarity",
                round(result["polarity"], 3) if result.get("polarity") is not None else "N/A"
            )

            c3.metric(
                "Subjectivity",
                round(result["subjectivity"], 3) if result.get("subjectivity") is not None else "N/A"
            )

            st.subheader(
                "📝 Text Statistics"
            )

            c1, c2, c3, c4 = (
                st.columns(4)
            )

            c1.metric(
                "Characters",
                stats["characters"]
            )

            c2.metric(
                "Words",
                stats["words"]
            )

            c3.metric(
                "Unique Words",
                stats["unique_words"]
            )

            c4.metric(
                "Sentences",
                stats["sentences"]
            )

            st.subheader(
                "🔑 Top Keywords"
            )

            keyword_df = pd.DataFrame(
                keywords,
                columns=[
                    "Keyword",
                    "Frequency"
                ]
            )

            st.dataframe(
                keyword_df,
                width="stretch",
                hide_index=True
            )

            st.subheader(
                "🧠 Advanced NLP Summary"
            )

            st.json(
                summary
            )


# ============================================================
# CUSTOMER SEGMENTATION
# ============================================================

elif page == "👥 Customer Segmentation":

    st.header(
        "👥 Customer Segmentation"
    )

    st.write(
        "Segment customers using Recency, "
        "Frequency and Monetary (RFM) analysis."
    )

    uploaded = st.file_uploader(
        "Upload customer transaction CSV",
        type=["csv"],
        key="segmentation_csv"
    )

    if uploaded:

        data = pd.read_csv(
            uploaded
        )

        st.write(
            "Dataset preview"
        )

        st.dataframe(
            data.head(),
            width="stretch"
        )

        columns = data.columns.tolist()

        if len(columns) >= 3:

            c1, c2, c3 = (
                st.columns(3)
            )

            customer_col = c1.selectbox(
                "Customer column",
                columns,
                key="seg_customer"
            )

            date_col = c2.selectbox(
                "Date column",
                columns,
                key="seg_date"
            )

            value_col = c3.selectbox(
                "Value / Sales column",
                columns,
                key="seg_value"
            )

            clusters = st.slider(
                "Number of clusters",
                min_value=2,
                max_value=6,
                value=4
            )

            if st.button(
                "👥 Run Customer Segmentation",
                type="primary"
            ):

                try:

                    segmenter = (
                        CustomerSegmentation(
                            data
                        )
                    )

                    rfm = segmenter.run(
                        customer_col,
                        date_col,
                        value_col,
                        clusters
                    )

                    st.subheader(
                        "📊 Customer Segments"
                    )

                    st.dataframe(
                        rfm,
                        width="stretch",
                        hide_index=True
                    )

                    summary = (
                        segmenter
                        .segment_summary(
                            rfm
                        )
                    )

                    st.subheader(
                        "📈 Segment Summary"
                    )

                    st.dataframe(
                        summary,
                        width="stretch",
                        hide_index=True
                    )

                    if not summary.empty:

                        st.bar_chart(
                            summary
                            .set_index(
                                "Segment"
                            )[
                                "Customers"
                            ]
                        )

                except Exception as e:

                    st.error(
                        f"Segmentation error: {e}"
                    )

    else:

        st.info(
            "Upload a CSV containing customer, "
            "date and transaction value columns "
            "to run RFM segmentation."
        )


# ============================================================
# FRAUD DETECTION
# ============================================================

elif page == "🚨 Fraud Detection":

    st.header(
        "🚨 Fraud Detection"
    )

    st.write(
        "Train a Random Forest model to identify "
        "potentially fraudulent transactions."
    )

    uploaded = st.file_uploader(
        "Upload fraud transaction CSV",
        type=["csv"],
        key="fraud_csv"
    )

    if uploaded:

        data = pd.read_csv(
            uploaded
        )

        st.dataframe(
            data.head(),
            width="stretch"
        )

        target = st.selectbox(
            "Select fraud target column",
            data.columns.tolist(),
            key="fraud_target"
        )

        if st.button(
            "🚨 Train Fraud Model",
            type="primary"
        ):

            try:

                detector = FraudDetector(
                    data
                )

                metrics = (
                    detector
                    .train_model(
                        target
                    )
                )

                c1, c2, c3, c4 = (
                    st.columns(4)
                )

                c1.metric(
                    "Accuracy",
                    f"{metrics['accuracy']:.2%}"
                )

                c2.metric(
                    "Precision",
                    f"{metrics['precision']:.2%}"
                )

                c3.metric(
                    "Recall",
                    f"{metrics['recall']:.2%}"
                )

                c4.metric(
                    "F1 Score",
                    f"{metrics['f1']:.2%}"
                )

                st.subheader(
                    "🔍 Feature Importance"
                )

                importance = (
                    detector
                    .feature_importance()
                )

                st.dataframe(
                    importance,
                    width="stretch",
                    hide_index=True
                )

                st.bar_chart(
                    importance
                    .set_index(
                        "Feature"
                    )[
                        "Importance"
                    ]
                )

                st.session_state[
                    "fraud_detector"
                ] = detector
                st.session_state["fraud_dataset_signature"] = (
                    target,
                    tuple(data.columns.astype(str)),
                    data.shape,
                    int(pd.util.hash_pandas_object(data, index=True).sum()),
                )

            except Exception as e:

                st.error(
                    f"Fraud model error: {e}"
                )

        st.divider()
        st.subheader("?? Live Fraud Prediction")

        current_signature = (
            target,
            tuple(data.columns.astype(str)),
            data.shape,
            int(pd.util.hash_pandas_object(data, index=True).sum()),
        )

        saved_detector = st.session_state.get("fraud_detector")
        saved_signature = st.session_state.get("fraud_dataset_signature")

        if saved_detector is not None:
            if saved_signature != current_signature:
                st.warning(
                    "The uploaded dataset or target has changed. "
                    "Please train the model again before predicting."
                )
            else:
                feature_columns = [
                    column for column in data.columns
                    if column != target
                ]

                if not feature_columns:
                    st.warning("No input features are available.")
                else:
                    st.write(
                        "Enter transaction details to predict "
                        "whether the transaction is fraudulent."
                    )

                    with st.form("live_fraud_prediction_form"):
                        input_values = {}
                        input_columns = st.columns(2)

                        for index, column in enumerate(feature_columns):
                            with input_columns[index % 2]:
                                if pd.api.types.is_numeric_dtype(data[column]):
                                    values = pd.to_numeric(
                                        data[column], errors="coerce"
                                    ).replace([float("inf"), float("-inf")], float("nan")).dropna()

                                    default_value = (
                                        float(values.median())
                                        if not values.empty else 0.0
                                    )

                                    input_values[column] = st.number_input(
                                        str(column),
                                        value=default_value,
                                        key=f"live_fraud_input_{index}",
                                    )
                                else:
                                    values = data[column].dropna()
                                    default_value = (
                                        str(values.mode().iloc[0])
                                        if not values.empty else ""
                                    )

                                    input_values[column] = st.text_input(
                                        str(column),
                                        value=default_value,
                                        key=f"live_fraud_input_{index}",
                                    )

                        predict_clicked = st.form_submit_button(
                            "?? Predict Transaction",
                            type="primary",
                        )

                    if predict_clicked:
                        try:
                            transaction = pd.DataFrame(
                                [input_values],
                                columns=feature_columns,
                            )

                            prediction_result = saved_detector.predict(
                                transaction
                            )

                            predicted_class = int(
                                prediction_result.iloc[0]["Fraud Prediction"]
                            )
                            probability = float(
                                prediction_result.iloc[0]["Fraud Probability"]
                            )
                            risk = prediction_result.iloc[0]["Risk Level"]

                            prediction_label = (
                                "Fraud" if predicted_class == 1 else "Normal"
                            )

                            st.subheader("Prediction Result")

                            result_columns = st.columns(3)
                            result_columns[0].metric(
                                "Prediction", prediction_label
                            )
                            result_columns[1].metric(
                                "Fraud Probability", f"{probability:.2%}"
                            )
                            result_columns[2].metric(
                                "Risk Level", risk
                            )

                            st.write("Transaction Details")
                            st.dataframe(
                                transaction,
                                width="stretch",
                                hide_index=True,
                            )

                        except Exception as e:
                            st.error(f"Prediction error: {e}")

    else:

        st.info(
            "Upload a labelled transaction CSV "
            "to train the fraud detection model."
        )

# ============================================================
# SALES FORECASTING
# ============================================================

elif page == "📈 Sales Forecasting":

    st.header("📈 Sales Forecasting")

    st.write(
        "Analyze historical sales trends, "
        "moving averages, model accuracy and future sales."
    )

    uploaded = st.file_uploader(
        "Upload sales CSV",
        type=["csv"],
        key="forecast_csv"
    )

    if uploaded:

        try:
            data = pd.read_csv(uploaded)

            st.dataframe(
                data.head(),
                width="stretch"
            )

            columns = data.columns.tolist()

            if len(columns) >= 2:

                c1, c2 = st.columns(2)

                date_col = c1.selectbox(
                    "Date column",
                    columns,
                    key="forecast_date"
                )

                sales_col = c2.selectbox(
                    "Sales column",
                    columns,
                    key="forecast_sales"
                )

                periods = st.slider(
                    "Forecast days",
                    min_value=1,
                    max_value=30,
                    value=7
                )

                if st.button(
                    "📈 Generate Forecast",
                    type="primary"
                ):

                    try:
                        forecaster = SalesForecaster(data)

                        prepared = forecaster.prepare_data(
                            date_col,
                            sales_col
                        )

                        trend = forecaster.trend(
                            date_col,
                            sales_col
                        )

                        moving = forecaster.moving_average(
                            date_col,
                            sales_col,
                            3
                        )

                        forecast = forecaster.forecast(
                            date_col,
                            sales_col,
                            periods
                        )

                        summary = forecaster.summary(
                            date_col,
                            sales_col,
                            periods
                        )

                        evaluation = forecaster.evaluate(
                            date_col,
                            sales_col
                        )

                        # SUMMARY METRICS

                        st.subheader("Forecast Summary")

                        c1, c2, c3 = st.columns(3)

                        c1.metric(
                            "Historical Sales",
                            f"{summary['historical_sales']:.2f}"
                        )

                        c2.metric(
                            "Forecast Sales",
                            f"{summary['forecast_sales']:.2f}"
                        )

                        c3.metric(
                            "Trend",
                            trend["direction"]
                        )

                        # MODEL ACCURACY

                        st.subheader(
                            "🎯 Model Accuracy Evaluation"
                        )

                        acc1, acc2, acc3 = st.columns(3)

                        acc1.metric(
                            "MAE",
                            f"{evaluation['MAE']:.2f}"
                        )

                        acc2.metric(
                            "RMSE",
                            f"{evaluation['RMSE']:.2f}"
                        )

                        if evaluation["MAPE"] is not None:
                            acc3.metric(
                                "MAPE",
                                f"{evaluation['MAPE']:.2f}%"
                            )
                        else:
                            acc3.metric(
                                "MAPE",
                                "N/A"
                            )

                        st.caption(
                            f"Training records: "
                            f"{evaluation['Training Records']} | "
                            f"Testing records: "
                            f"{evaluation['Testing Records']} | "
                            f"Zero values excluded from MAPE: "
                            f"{evaluation['MAPE excluded zeros']}"
                        )

                        st.subheader(
                            "Actual vs Predicted Sales"
                        )

                        st.dataframe(
                            evaluation["Predictions"],
                            width="stretch",
                            hide_index=True
                        )

                        # HISTORICAL SALES

                        st.subheader(
                            "📊 Historical Sales"
                        )

                        historical_chart = (
                            prepared
                            .set_index(date_col)[[sales_col]]
                        )

                        st.line_chart(historical_chart)

                        # MOVING AVERAGE

                        st.subheader(
                            "📉 Moving Average"
                        )

                        moving_chart = (
                            moving
                            .set_index(date_col)[
                                [sales_col, "Moving Average"]
                            ]
                        )

                        st.line_chart(moving_chart)

                        # FUTURE FORECAST

                        st.subheader(
                            "🔮 Future Sales Forecast"
                        )

                        st.dataframe(
                            forecast,
                            width="stretch",
                            hide_index=True
                        )

                        st.line_chart(
                            forecast.set_index("Date")[
                                ["Forecast Sales"]
                            ]
                        )

                        st.success(
                            f"Forecast completed for "
                            f"the next {periods} days."
                        )

                    except Exception as e:
                        st.error(
                            f"Forecasting error: {e}"
                        )

            else:
                st.warning(
                    "CSV must contain at least two columns."
                )

        except Exception as e:
            st.error(
                f"Unable to read CSV: {e}"
            )

    else:
        st.info(
            "Upload a CSV containing a date "
            "column and a sales/revenue column."
        )

# ============================================================
# BUSINESS ANALYTICS
# ============================================================

elif page == "📊 Business Analytics":

    st.header(
        "📊 Business Analytics"
    )

    st.write(
        "Generate KPIs, group analysis, "
        "customer analysis and business insights."
    )

    uploaded = st.file_uploader(
        "Upload business CSV",
        type=["csv"],
        key="business_csv"
    )

    if uploaded:

        data = pd.read_csv(
            uploaded
        )

        st.dataframe(
            data.head(),
            width="stretch"
        )

        numeric_columns = (
            data
            .select_dtypes(
                include="number"
            )
            .columns
            .tolist()
        )

        if numeric_columns:

            value_col = st.selectbox(
                "Select numeric value column",
                numeric_columns,
                key="business_value"
            )

            if st.button(
                "📊 Analyze Business Data",
                type="primary"
            ):

                try:

                    business = (
                        BusinessAnalytics(
                            data
                        )
                    )

                    summary = (
                        business
                        .summary()
                    )

                    kpi = (
                        business
                        .calculate_kpi(
                            value_col
                        )
                    )

                    insights = (
                        business
                        .generate_insights(
                            value_col
                        )
                    )

                    c1, c2, c3 = (
                        st.columns(3)
                    )

                    c1.metric(
                        "Rows",
                        summary["rows"]
                    )

                    c2.metric(
                        "Columns",
                        summary["columns"]
                    )

                    c3.metric(
                        "Numeric Columns",
                        summary[
                            "total_numeric_columns"
                        ]
                    )

                    st.subheader(
                        "💰 KPI Analysis"
                    )

                    st.json(
                        kpi
                    )

                    st.subheader(
                        "💡 Business Insights"
                    )

                    for insight in insights:

                        st.info(
                            insight
                        )

                    st.subheader(
                        "🚨 Outlier Analysis"
                    )

                    outliers = (
                        business
                        .detect_outliers(
                            value_col
                        )
                    )

                    st.write(
                        f"Outliers detected: "
                        f"**{outliers['count']}**"
                    )

                    st.write(
                        f"Lower bound: "
                        f"**{outliers['lower_bound']:.2f}**"
                    )

                    st.write(
                        f"Upper bound: "
                        f"**{outliers['upper_bound']:.2f}**"
                    )

                    if outliers["count"] > 0:

                        st.dataframe(
                            outliers["outliers"],
                            width="stretch",
                            hide_index=True
                        )

                except Exception as e:

                    st.error(
                        f"Business analytics error: {e}"
                    )

        else:

            st.warning(
                "No numeric columns found in this dataset."
            )

    else:

        st.info(
            "Upload a business dataset CSV to begin analysis."
        )


# ============================================================
# EDA & STATISTICS
# ============================================================

elif page == "🔬 EDA & Statistics":

    st.header(
        "🔬 EDA & Statistics"
    )

    st.write(
        "Explore data quality, descriptive statistics, "
        "correlations and distributions."
    )

    uploaded = st.file_uploader(
        "Upload CSV for EDA",
        type=["csv"],
        key="eda_csv"
    )

    if uploaded:

        data = pd.read_csv(
            uploaded
        )

        eda = EDAAnalyzer(
            data
        )

        stats = StatisticsAnalyzer(
            data
        )

        summary = eda.summary()

        c1, c2, c3, c4 = (
            st.columns(4)
        )

        c1.metric(
            "Rows",
            summary["rows"]
        )

        c2.metric(
            "Columns",
            summary["columns"]
        )

        c3.metric(
            "Missing Values",
            summary["missing_values"]
        )

        c4.metric(
            "Duplicates",
            summary["duplicate_rows"]
        )

        st.subheader(
            "👀 Dataset Preview"
        )

        st.dataframe(
            data.head(20),
            width="stretch",
            hide_index=True
        )

        st.subheader(
            "📋 Data Types"
        )

        st.dataframe(
            eda
            .data_types()
            .rename(
                "Data Type"
            )
            .to_frame(),
            width="stretch"
        )

        st.subheader(
            "📊 Descriptive Statistics"
        )

        st.dataframe(
            stats.numeric_summary(),
            width="stretch"
        )

        st.subheader(
            "🔗 Correlation Matrix"
        )

        correlation = (
            eda.correlation()
        )

        if not correlation.empty:

            st.dataframe(
                correlation,
                width="stretch"
            )

        else:

            st.info(
                "No numeric columns available."
            )

        numeric_columns = (
            eda.numerical_columns()
        )

        categorical_columns = (
            eda.categorical_columns()
        )

        if numeric_columns:

            st.subheader(
                "📈 Numeric Visualization"
            )

            selected_numeric = st.selectbox(
                "Select numeric column",
                numeric_columns,
                key="eda_numeric"
            )

            fig = (
                VisualizationEngine
                .histogram(
                    data,
                    selected_numeric
                )
            )

            st.plotly_chart(
                fig,
                width="stretch"
            )

        if categorical_columns:

            st.subheader(
                "📊 Categorical Visualization"
            )

            selected_category = st.selectbox(
                "Select categorical column",
                categorical_columns,
                key="eda_category"
            )

            fig = (
                VisualizationEngine
                .bar_chart(
                    data,
                    selected_category
                )
            )

            st.plotly_chart(
                fig,
                width="stretch"
            )

    else:

        st.info(
            "Upload a CSV dataset to perform EDA."
        )


# ============================================================
# MACHINE LEARNING
# ============================================================

elif page == "🤖 Machine Learning":

    st.header(
        "🤖 Machine Learning"
    )

    st.write(
        "Train classification or regression "
        "models on uploaded datasets."
    )

    uploaded = st.file_uploader(
        "Upload ML dataset CSV",
        type=["csv"],
        key="ml_csv"
    )

    if uploaded:

        data = pd.read_csv(
            uploaded
        )

        st.dataframe(
            data.head(),
            width="stretch"
        )

        target = st.selectbox(
            "Select target column",
            data.columns.tolist(),
            key="ml_target"
        )

        task = st.radio(
            "Machine Learning Task",
            [
                "Classification",
                "Regression"
            ],
            horizontal=True
        )

        if task == "Classification":

            model_name = st.selectbox(
                "Select Classification Model",
                [
                    "Random Forest",
                    "Logistic Regression",
                    "Decision Tree"
                ]
            )

        else:

            model_name = st.selectbox(
                "Select Regression Model",
                [
                    "Random Forest",
                    "Linear Regression"
                ]
            )

        if st.button(
            "🤖 Train Machine Learning Model",
            type="primary"
        ):

            try:

                ml = MLAnalyzer(
                    data
                )

                if task == "Classification":

                    result = (
                        ml.classification(
                            target,
                            model_name
                        )
                    )

                    c1, c2, c3, c4 = (
                        st.columns(4)
                    )

                    c1.metric(
                        "Accuracy",
                        f"{result['accuracy']:.2%}"
                    )

                    c2.metric(
                        "Precision",
                        f"{result['precision']:.2%}"
                    )

                    c3.metric(
                        "Recall",
                        f"{result['recall']:.2%}"
                    )

                    c4.metric(
                        "F1 Score",
                        f"{result['f1']:.2%}"
                    )

                else:

                    result = (
                        ml.regression(
                            target,
                            model_name
                        )
                    )

                    c1, c2, c3 = (
                        st.columns(3)
                    )

                    c1.metric(
                        "R²",
                        f"{result['r2']:.4f}"
                    )

                    c2.metric(
                        "MAE",
                        f"{result['mae']:.4f}"
                    )

                    c3.metric(
                        "RMSE",
                        f"{result['rmse']:.4f}"
                    )

                st.success(
                    f"{model_name} trained successfully."
                )

            except Exception as e:

                st.error(
                    f"Machine learning error: {e}"
                )

    else:

        st.info(
            "Upload a dataset CSV to train "
            "a machine-learning model."
        )


# ============================================================
# KNOWLEDGE GRAPH
# ============================================================

elif page == "🕸️ Knowledge Graph":

    st.header(
        "🕸️ Interactive Knowledge Graph"
    )

    st.write(
        "Explore relationships between conversations, "
        "speakers, languages, events and transcripts."
    )

    try:

        from streamlit_agraph import (
            agraph,
            Node,
            Edge,
            Config
        )

        if df.empty:

            st.info(
                "No conversation data available."
            )

        else:

            nodes = []
            edges = []

            node_ids = set()
            edge_ids = set()


            def add_node(
                node_id,
                label,
                size=25
            ):

                if node_id not in node_ids:

                    nodes.append(
                        Node(
                            id=node_id,
                            label=label,
                            size=size,
                            shape="dot"
                        )
                    )

                    node_ids.add(
                        node_id
                    )


            def add_edge(
                source,
                target,
                label
            ):

                edge_key = (
                    f"{source}__"
                    f"{target}__"
                    f"{label}"
                )

                if edge_key not in edge_ids:

                    edges.append(
                        Edge(
                            source=source,
                            target=target,
                            label=label
                        )
                    )

                    edge_ids.add(
                        edge_key
                    )


            for _, row in df.iterrows():

                conversation_id = (
                    str(row["id"])
                )

                conversation_node = (
                    f"conversation_{conversation_id}"
                )

                add_node(
                    conversation_node,
                    f"Conversation {conversation_id}",
                    35
                )

                speaker = row["speaker"]

                if pd.notna(speaker):

                    speaker_node = (
                        "speaker_"
                        + str(speaker)
                        .replace(
                            " ",
                            "_"
                        )
                    )

                    add_node(
                        speaker_node,
                        str(speaker),
                        30
                    )

                    add_edge(
                        speaker_node,
                        conversation_node,
                        "SPOKE_IN"
                    )

                language = row["language"]

                if pd.notna(language):

                    language_node = (
                        "language_"
                        + str(language)
                        .replace(
                            " ",
                            "_"
                        )
                    )

                    add_node(
                        language_node,
                        str(language),
                        30
                    )

                    add_edge(
                        conversation_node,
                        language_node,
                        "HAS_LANGUAGE"
                    )

                transcript = row["transcript"]

                if pd.notna(transcript):

                    transcript_node = (
                        f"transcript_{conversation_id}"
                    )

                    short_text = str(
                        transcript
                    )

                    if len(short_text) > 35:

                        short_text = (
                            short_text[:35]
                            + "..."
                        )

                    add_node(
                        transcript_node,
                        short_text,
                        20
                    )

                    add_edge(
                        conversation_node,
                        transcript_node,
                        "HAS_TRANSCRIPT"
                    )

                for index, event in enumerate(
                    parse_events(
                        row["events"]
                    )
                ):

                    if isinstance(event, dict):

                        event_type = (
                            event.get(
                                "type",
                                "Unknown"
                            )
                        )

                    else:

                        event_type = str(
                            event
                        )

                    event_node = (
                        f"event_"
                        f"{conversation_id}_"
                        f"{index}"
                    )

                    add_node(
                        event_node,
                        event_type,
                        25
                    )

                    add_edge(
                        conversation_node,
                        event_node,
                        "HAS_EVENT"
                    )


            config = Config(
                width=1200,
                height=700,
                directed=True,
                physics=True,
                hierarchical=False
            )


            agraph(
                nodes=nodes,
                edges=edges,
                config=config
            )

    except ImportError:

        st.error(
            "streamlit-agraph is not installed. "
            "Run: pip install streamlit-agraph"
        )

    except Exception as e:

        st.error(
            f"Knowledge Graph error: {e}"
        )


# ============================================================
# CONVERSATION DATABASE
# ============================================================

elif page == "💾 Conversation Database":

    st.header(
        "💾 Conversation Database"
    )

    st.write(
        "View and download stored conversation records."
    )

    if df.empty:

        st.info(
            "No conversations stored in the database."
        )

    else:

        st.dataframe(
            df,
            width="stretch",
            hide_index=True
        )

        csv_data = df.to_csv(
            index=False
        )

        st.download_button(
            "⬇️ Download Conversations CSV",
            csv_data,
            "voxintel_conversations.csv",
            "text/csv"
        )


# ============================================================
# ANALYTICS
# ============================================================

elif page == "📈 Analytics":

    st.header(
        "📈 Conversation Analytics"
    )

    if df.empty:

        st.info(
            "No conversation data available."
        )

    else:

        st.subheader(
            "🌐 Language Analytics"
        )

        language_counts = (
            df["language"]
            .fillna("Unknown")
            .value_counts()
        )

        st.bar_chart(
            language_counts
        )


        st.subheader(
            "👤 Speaker Analytics"
        )

        speaker_counts = (
            df["speaker"]
            .fillna("Unknown")
            .value_counts()
        )

        st.bar_chart(
            speaker_counts
        )


        st.subheader(
            "📝 Conversation Length"
        )

        conversation_lengths = (
            df["transcript"]
            .fillna("")
            .astype(str)
            .str.split()
            .str.len()
        )

        st.bar_chart(
            conversation_lengths
        )


        st.subheader(
            "🧠 Event Analytics"
        )

        counts = event_counts(
            df
        )

        if counts:

            event_df = pd.DataFrame(
                list(counts.items()),
                columns=[
                    "Event",
                    "Count"
                ]
            )

            st.bar_chart(
                event_df.set_index(
                    "Event"
                )
            )

        else:

            st.info(
                "No events detected."
            )


# ============================================================
# FOOTER
# ============================================================

st.markdown("---")

st.caption(
    "🎙️ VOXINTEL — Multilingual Conversation "
    "Intelligence & Business Analytics Platform"
)