import streamlit as st
import plotly.express as px
import pandas as pd

st.title("VOXINTEL Plotly Rendering Test")

df = pd.DataFrame({
    "Date": pd.date_range("2026-11-01", periods=7),
    "Conversations": [2, 4, 1, 5, 3, 6, 2]
})

fig = px.line(
    df,
    x="Date",
    y="Conversations",
    markers=True,
    title="Test Conversation Trend"
)

st.plotly_chart(fig, width="stretch")

st.success("If you can see the chart above, Plotly rendering works.")
