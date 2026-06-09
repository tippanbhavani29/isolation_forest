import streamlit as st
import pandas as pd
import plotly.express as px

# =============================
# PAGE
# =============================

st.set_page_config(
    page_title="Isolation Forest",
    page_icon="🚨",
    layout="wide"
)

df = pd.read_csv(
    "anomaly_data.csv"
)

# =============================
# TITLE
# =============================

st.title(
    "🚨 Anomaly Detection using Isolation Forest"
)

# =============================
# SIDEBAR
# =============================

st.sidebar.title(
    "Controls"
)

features = df.columns[:-1]

x_feature = st.sidebar.selectbox(
    "X Axis",
    features
)

y_feature = st.sidebar.selectbox(
    "Y Axis",
    features,
    index=1
)

show_anomalies = st.sidebar.checkbox(
    "Show Only Anomalies"
)

# =============================
# FILTER
# =============================

if show_anomalies:

    plot_df = df[
        df["Anomaly"] == -1
    ]

else:

    plot_df = df

# =============================
# METRICS
# =============================

normal = len(
    df[df["Anomaly"] == 1]
)

anomaly = len(
    df[df["Anomaly"] == -1]
)

c1,c2,c3 = st.columns(3)

c1.metric(
    "Records",
    len(df)
)

c2.metric(
    "Normal",
    normal
)

c3.metric(
    "Anomalies",
    anomaly
)

# =============================
# SCATTER
# =============================

st.subheader(
    "Anomaly Visualization"
)

fig1 = px.scatter(
    plot_df,
    x=x_feature,
    y=y_feature,
    color="Anomaly",
    title="Isolation Forest Detection"
)

st.plotly_chart(
    fig1,
    use_container_width=True
)

# =============================
# HISTOGRAM
# =============================

st.subheader(
    "Feature Distribution"
)

feature = st.selectbox(
    "Select Feature",
    features
)

fig2 = px.histogram(
    df,
    x=feature,
    color="Anomaly"
)

st.plotly_chart(
    fig2,
    use_container_width=True
)

# =============================
# BOXPLOT
# =============================

fig3 = px.box(
    df,
    y=feature,
    color="Anomaly"
)

st.plotly_chart(
    fig3,
    use_container_width=True
)

# =============================
# DATASET
# =============================

st.subheader(
    "Dataset"
)

st.dataframe(
    df.head()
)