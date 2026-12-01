from pathlib import Path

dashboard = Path("voxintel_dashboard.py")
backup = Path("voxintel_dashboard_backup3.py")

text = dashboard.read_text(encoding="utf-8")

start_marker = 'if page == "📊 Dashboard":'
end_marker = "# ============================================================\n# SPEECH TO TEXT"

start = text.find(start_marker)
end = text.find(end_marker)

if start == -1 or end == -1:
    raise SystemExit("Dashboard markers not found. No changes made.")

new_dashboard = '''if page == "📊 Dashboard":

    st.header("📊 VOXINTEL Intelligence Dashboard")
    st.caption(
        "AI-powered multilingual conversation intelligence, "
        "customer insights and business analytics"
    )

    total_conversations = len(df)

    if not df.empty:

        total_words = sum(
            len(str(value).split())
            for value in df["transcript"]
        )

        average_words = (
            total_words / total_conversations
            if total_conversations else 0
        )

        total_speakers = df["speaker"].dropna().nunique()
        total_languages = df["language"].dropna().nunique()
        total_events = sum(event_counts(df).values())

        sentiment_analyzer = SentimentAnalyzer()
        sentiment_results = []

        for transcript in df["transcript"].fillna(""):
            try:
                result = sentiment_analyzer.analyze(str(transcript))
                sentiment_results.append(
                    result.get("sentiment", "Unknown")
                )
            except Exception:
                sentiment_results.append("Unknown")

        sentiment_series = pd.Series(sentiment_results)

        positive_count = int(
            (sentiment_series == "Positive").sum()
        )

        neutral_count = int(
            (sentiment_series == "Neutral").sum()
        )

        negative_count = int(
            (sentiment_series == "Negative").sum()
        )

        valid_sentiments = (
            positive_count +
            neutral_count +
            negative_count
        )

        positive_percent = (
            positive_count / valid_sentiments * 100
            if valid_sentiments else 0
        )

        if not df["language"].dropna().empty:
            top_language = (
                df["language"]
                .dropna()
                .astype(str)
                .value_counts()
                .index[0]
            )
        else:
            top_language = "N/A"

        if not df["speaker"].dropna().empty:
            top_speaker = (
                df["speaker"]
                .dropna()
                .astype(str)
                .value_counts()
                .index[0]
            )
        else:
            top_speaker = "N/A"

    else:

        total_words = 0
        average_words = 0
        total_speakers = 0
        total_languages = 0
        total_events = 0

        positive_count = 0
        neutral_count = 0
        negative_count = 0
        positive_percent = 0

        top_language = "N/A"
        top_speaker = "N/A"

    st.subheader("📌 Executive Overview")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Conversations", total_conversations)
    col2.metric("Total Words", f"{total_words:,}")
    col3.metric("Active Speakers", total_speakers)
    col4.metric("Languages", total_languages)

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Avg Words / Conversation",
        f"{average_words:.1f}"
    )

    col2.metric("Events Detected", total_events)

    col3.metric(
        "Positive Sentiment",
        f"{positive_percent:.1f}%"
    )

    col4.metric("System Status", "ONLINE")

    st.markdown("---")

    col1, col2 = st.columns(2)

    with col1:

        st.subheader("📈 Conversation Trend")

        if not df.empty and "timestamp" in df.columns:

            trend_df = df.copy()

            trend_df["timestamp"] = pd.to_datetime(
                trend_df["timestamp"],
                errors="coerce"
            )

            trend_df = trend_df.dropna(
                subset=["timestamp"]
            )

            if not trend_df.empty:

                trend_df["Date"] = (
                    trend_df["timestamp"].dt.date
                )

                daily_trend = (
                    trend_df
                    .groupby("Date")
                    .size()
                    .rename("Conversations")
                )

                st.line_chart(daily_trend)

            else:
                st.info(
                    "Not enough timestamp data for a trend chart."
                )

        else:
            st.info(
                "Timestamp data is not available."
            )

    with col2:

        st.subheader("😊 Sentiment Overview")

        sentiment_chart = pd.DataFrame(
            {
                "Sentiment": [
                    "Positive",
                    "Neutral",
                    "Negative"
                ],
                "Conversations": [
                    positive_count,
                    neutral_count,
                    negative_count
                ]
            }
        )

        if sentiment_chart["Conversations"].sum() > 0:

            st.bar_chart(
                sentiment_chart.set_index("Sentiment")
            )

        else:
            st.info(
                "Sentiment data will appear after conversations are analyzed."
            )

    col1, col2 = st.columns(2)

    with col1:

        st.subheader("🌐 Language Distribution")

        if not df.empty:

            language_counts = (
                df["language"]
                .fillna("Unknown")
                .astype(str)
                .value_counts()
            )

            st.bar_chart(language_counts)

        else:
            st.info("No language data available.")

    with col2:

        st.subheader("🗣️ Speaker Activity")

        if not df.empty:

            speaker_counts = (
                df["speaker"]
                .fillna("Unknown")
                .astype(str)
                .value_counts()
            )

            st.bar_chart(speaker_counts)

        else:
            st.info("No speaker data available.")

    st.markdown("---")

    st.subheader("🤖 AI & Machine Learning Insights")

    ai1, ai2, ai3 = st.columns(3)

    with ai1:
        st.info(
            f"**🧠 NLP Intelligence**\n\n"
            f"Conversations analyzed: **{total_conversations}**\n\n"
            f"Positive: **{positive_count}**\n\n"
            f"Negative: **{negative_count}**"
        )

    with ai2:
        st.info(
            f"**👥 Customer Intelligence**\n\n"
            f"Active speakers: **{total_speakers}**\n\n"
            f"Top speaker: **{top_speaker}**\n\n"
            f"Avg length: **{average_words:.1f} words**"
        )

    with ai3:
        st.info(
            f"**🌍 Multilingual Intelligence**\n\n"
            f"Languages detected: **{total_languages}**\n\n"
            f"Top language: **{top_language}**\n\n"
            f"Events detected: **{total_events}**"
        )

    st.subheader("📊 Conversation Event Analytics")

    events = event_counts(df)

    if events:

        event_df = (
            pd.Series(events)
            .sort_values(ascending=False)
            .rename("Events")
        )

        st.bar_chart(event_df)

    else:
        st.info("No conversation events detected yet.")

    st.markdown("---")

    st.subheader("💼 Business Intelligence Summary")

    bi1, bi2, bi3, bi4 = st.columns(4)

    bi1.metric(
        "Conversation Volume",
        total_conversations
    )

    bi2.metric(
        "Avg Engagement",
        f"{average_words:.1f} words"
    )

    bi3.metric(
        "Top Language",
        top_language
    )

    bi4.metric(
        "Detected Events",
        total_events
    )

    st.subheader("🕒 Recent Conversations")

    if not df.empty:

        recent_columns = [
            column
            for column in [
                "id",
                "timestamp",
                "transcript",
                "language",
                "speaker"
            ]
            if column in df.columns
        ]

        st.dataframe(
            df.head(10)[recent_columns],
            width="stretch",
            hide_index=True
        )

    else:
        st.info(
            "No conversations stored yet. "
            "Use Speech-to-Text to create your first conversation."
        )

    st.markdown("---")

    st.subheader("🚀 VOXINTEL Data Science Platform")

    cards = [
        (
            "😊 NLP",
            "Text analysis, keywords and sentiment intelligence"
        ),
        (
            "👥 Segmentation",
            "Customer segmentation and behavioral intelligence"
        ),
        (
            "🚨 Fraud Detection",
            "Machine-learning based fraud risk analysis"
        ),
        (
            "📈 Forecasting",
            "Sales trends and predictive forecasting"
        ),
        (
            "🔬 EDA",
            "Exploratory data analysis and statistics"
        ),
        (
            "🤖 Machine Learning",
            "Classification and regression intelligence"
        )
    ]

    cols = st.columns(3)

    for i, (title, description) in enumerate(cards):

        with cols[i % 3]:

            st.info(
                f"**{title}**\n\n{description}"
            )


'''

updated = (
    text[:start]
    + new_dashboard
    + end_marker
    + text[end + len(end_marker):]
)

dashboard.write_text(
    updated,
    encoding="utf-8"
)

print("Dashboard upgraded successfully.")
print("Backup preserved: voxintel_dashboard_backup3.py")