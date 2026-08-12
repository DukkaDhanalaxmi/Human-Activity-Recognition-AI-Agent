import time

import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from src.agent import HumanActivityAgent


# ============================================================
# PAGE CONFIG
# ============================================================

st.set_page_config(
    page_title="Human Activity AI",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ============================================================
# CUSTOM CSS
# ============================================================

st.markdown("""
<style>

.block-container {
    padding-top: 1.5rem;
    max-width: 1450px;
}

/* HERO */

.hero {
    padding: 35px;
    border-radius: 25px;
    text-align: center;
    border: 1px solid rgba(128,128,128,0.25);
    margin-bottom: 30px;
}

.hero-title {
    font-size: 45px;
    font-weight: 800;
}

.hero-subtitle {
    font-size: 18px;
    opacity: 0.7;
    margin-top: 8px;
}


/* CARDS */

.metric-card {
    padding: 22px;
    border-radius: 18px;
    border: 1px solid rgba(128,128,128,0.25);
    text-align: center;
    min-height: 135px;
}

.metric-icon {
    font-size: 30px;
}

.metric-label {
    font-size: 14px;
    opacity: 0.65;
    margin-top: 8px;
}

.metric-value {
    font-size: 25px;
    font-weight: 700;
    margin-top: 5px;
}


/* MAIN RESULT */

.result-card {
    padding: 35px;
    border-radius: 25px;
    text-align: center;
    border: 1px solid rgba(128,128,128,0.3);
    margin: 20px 0;
}

.result-title {
    font-size: 18px;
    opacity: 0.7;
}

.result-activity {
    font-size: 42px;
    font-weight: 800;
    margin: 10px;
}

.result-confidence {
    font-size: 20px;
}


/* INFO */

.info-card {
    padding: 25px;
    border-radius: 20px;
    border: 1px solid rgba(128,128,128,0.25);
    min-height: 200px;
}


/* FOOTER */

.footer {
    text-align: center;
    padding: 35px;
    margin-top: 40px;
    opacity: 0.55;
}

</style>
""", unsafe_allow_html=True)


# ============================================================
# HEADER
# ============================================================

st.markdown("""
<div class="hero">

<div class="hero-title">
🤖 Human Activity AI
</div>

<div class="hero-subtitle">
Intelligent Human Activity Recognition Dashboard
</div>

</div>
""", unsafe_allow_html=True)


# ============================================================
# LOAD MODEL
# ============================================================

@st.cache_resource
def load_agent():

    return HumanActivityAgent()


try:

    agent = load_agent()

except Exception as e:

    st.error("❌ Model loading failed.")

    st.code(str(e))

    st.stop()


# ============================================================
# SIDEBAR
# ============================================================

with st.sidebar:

    st.markdown("## 🤖 AI Control Center")

    st.markdown("---")

    uploaded_file = st.file_uploader(
        "📂 Upload Sensor CSV",
        type=["csv"],
        help="Upload test.csv or a compatible sensor dataset."
    )

    st.markdown("---")

    st.markdown("### 🧠 Model")

    st.info(
        """
        **Algorithm**

        Random Forest

        **Task**

        Classification
        """
    )

    st.markdown("### 🎯 Activities")

    activities = [
        "LAYING",
        "SITTING",
        "STANDING",
        "WALKING",
        "WALKING_DOWNSTAIRS",
        "WALKING_UPSTAIRS"
    ]

    for activity in activities:

        st.write(f"• {activity}")

    st.markdown("---")

    st.caption(
        "Human Activity Recognition AI Agent"
    )


# ============================================================
# WELCOME
# ============================================================

if uploaded_file is None:

    st.markdown("## 🚀 Welcome to Human Activity AI")

    st.write(
        "Upload a compatible sensor dataset and the "
        "AI model will automatically recognize human activities."
    )

    st.markdown("---")

    c1, c2, c3 = st.columns(3)

    with c1:

        st.markdown("""
        <div class="info-card">

        ### 📤 Upload

        Upload `test.csv` or another CSV
        containing the required sensor features.

        </div>
        """, unsafe_allow_html=True)

    with c2:

        st.markdown("""
        <div class="info-card">

        ### ⚡ Fast Prediction

        All samples are processed together
        using batch prediction.

        </div>
        """, unsafe_allow_html=True)

    with c3:

        st.markdown("""
        <div class="info-card">

        ### 📊 Visualize

        View activities, confidence scores,
        charts and detailed predictions.

        </div>
        """, unsafe_allow_html=True)

    st.info(
        "👈 Upload your CSV from the sidebar to begin."
    )

    st.stop()


# ============================================================
# READ DATA
# ============================================================

try:

    data = pd.read_csv(uploaded_file)

except Exception as e:

    st.error("❌ Could not read CSV.")

    st.code(str(e))

    st.stop()


# ============================================================
# DATA OVERVIEW
# ============================================================

st.markdown("## 📊 Dataset Overview")

c1, c2, c3, c4 = st.columns(4)


with c1:

    st.markdown(f"""
    <div class="metric-card">

    <div class="metric-icon">📁</div>

    <div class="metric-label">
    FILE
    </div>

    <div class="metric-value">
    {uploaded_file.name}
    </div>

    </div>
    """, unsafe_allow_html=True)


with c2:

    st.markdown(f"""
    <div class="metric-card">

    <div class="metric-icon">🧾</div>

    <div class="metric-label">
    SAMPLES
    </div>

    <div class="metric-value">
    {len(data):,}
    </div>

    </div>
    """, unsafe_allow_html=True)


with c3:

    st.markdown(f"""
    <div class="metric-card">

    <div class="metric-icon">📊</div>

    <div class="metric-label">
    FEATURES
    </div>

    <div class="metric-value">
    {data.shape[1]:,}
    </div>

    </div>
    """, unsafe_allow_html=True)


with c4:

    st.markdown("""
    <div class="metric-card">

    <div class="metric-icon">🌲</div>

    <div class="metric-label">
    ALGORITHM
    </div>

    <div class="metric-value">
    Random Forest
    </div>

    </div>
    """, unsafe_allow_html=True)


# ============================================================
# DATA PREVIEW
# ============================================================

with st.expander("🔎 View Uploaded Dataset"):

    st.dataframe(
        data.head(10),
        use_container_width=True
    )


# ============================================================
# START PREDICTION
# ============================================================

st.markdown("---")

st.markdown("## ⚡ AI Prediction")

if st.button(
    "🚀 Predict Human Activities",
    type="primary",
    use_container_width=True
):

    start_time = time.perf_counter()

    with st.spinner(
        "🤖 AI is analyzing the sensor data..."
    ):

        try:

            # ==============================================
            # FAST BATCH PREDICTION
            # ==============================================

            results = agent.predict_batch(data)

            elapsed = (
                time.perf_counter() - start_time
            )

        except Exception as e:

            st.error(
                "❌ Prediction failed."
            )

            st.code(str(e))

            st.stop()


    # ======================================================
    # SUCCESS
    # ======================================================

    st.success(
        f"✅ Analysis completed in {elapsed:.3f} seconds"
    )


    # Save results
    st.session_state["results"] = results


# ============================================================
# DISPLAY RESULTS
# ============================================================

if "results" in st.session_state:

    results = st.session_state["results"]


    # ========================================================
    # SUMMARY
    # ========================================================

    st.markdown("## 🎯 AI Prediction Summary")


    most_common = (
        results["Activity"]
        .value_counts()
        .idxmax()
    )


    avg_confidence = (
        results["Confidence"]
        .mean()
    )


    total_predictions = len(results)


    c1, c2, c3, c4 = st.columns(4)


    with c1:

        st.markdown(f"""
        <div class="metric-card">

        <div class="metric-icon">🎯</div>

        <div class="metric-label">
        MOST DETECTED
        </div>

        <div class="metric-value">
        {most_common}
        </div>

        </div>
        """, unsafe_allow_html=True)


    with c2:

        st.markdown(f"""
        <div class="metric-card">

        <div class="metric-icon">📈</div>

        <div class="metric-label">
        AVG CONFIDENCE
        </div>

        <div class="metric-value">
        {avg_confidence:.2f}%
        </div>

        </div>
        """, unsafe_allow_html=True)


    with c3:

        st.markdown(f"""
        <div class="metric-card">

        <div class="metric-icon">🧾</div>

        <div class="metric-label">
        PREDICTIONS
        </div>

        <div class="metric-value">
        {total_predictions:,}
        </div>

        </div>
        """, unsafe_allow_html=True)


    with c4:

        st.markdown(f"""
        <div class="metric-card">

        <div class="metric-icon">⚡</div>

        <div class="metric-label">
        PREDICTION TIME
        </div>

        <div class="metric-value">
        Fast
        </div>

        </div>
        """, unsafe_allow_html=True)


    # ========================================================
    # MAIN RESULT
    # ========================================================

    st.markdown(f"""
    <div class="result-card">

    <div class="result-title">
    🤖 AI IDENTIFIED ACTIVITY
    </div>

    <div class="result-activity">
    {most_common}
    </div>

    <div class="result-confidence">
    Average Confidence:
    <b>{avg_confidence:.2f}%</b>
    </div>

    </div>
    """, unsafe_allow_html=True)


    # ========================================================
    # VISUALIZATION ROW
    # ========================================================

    st.markdown("## 📊 Activity Analytics")


    col1, col2 = st.columns(2)


    # ========================================================
    # BAR CHART
    # ========================================================

    with col1:

        counts = (
            results["Activity"]
            .value_counts()
            .reset_index()
        )

        counts.columns = [
            "Activity",
            "Count"
        ]


        fig_bar = px.bar(
            counts,
            x="Activity",
            y="Count",
            text="Count",
            title="Activity Distribution"
        )


        fig_bar.update_layout(
            height=450,
            xaxis_title="Activity",
            yaxis_title="Number of Samples"
        )


        st.plotly_chart(
            fig_bar,
            use_container_width=True
        )


    # ========================================================
    # DONUT CHART
    # ========================================================

    with col2:

        fig_pie = px.pie(
            counts,
            names="Activity",
            values="Count",
            hole=0.55,
            title="Activity Percentage"
        )


        fig_pie.update_layout(
            height=450
        )


        st.plotly_chart(
            fig_pie,
            use_container_width=True
        )


    # ========================================================
    # CONFIDENCE CHART
    # ========================================================

    st.markdown("## 🎯 Model Confidence")


    confidence_by_activity = (
        results
        .groupby("Activity")["Confidence"]
        .mean()
        .reset_index()
    )


    confidence_by_activity = (
        confidence_by_activity
        .sort_values(
            "Confidence",
            ascending=False
        )
    )


    fig_conf = px.bar(
        confidence_by_activity,
        x="Activity",
        y="Confidence",
        text="Confidence",
        title="Average Confidence by Activity"
    )


    fig_conf.update_traces(
        texttemplate="%{text:.2f}%",
        textposition="outside"
    )


    fig_conf.update_layout(
        height=450,
        yaxis_title="Confidence (%)",
        xaxis_title="Activity",
        yaxis_range=[0, 100]
    )


    st.plotly_chart(
        fig_conf,
        use_container_width=True
    )


    # ========================================================
    # INDIVIDUAL SAMPLE
    # ========================================================

    st.markdown("## 🔍 Explore Individual Prediction")


    selected_row = st.slider(
        "Select a sample",
        min_value=1,
        max_value=len(results),
        value=1
    )


    selected = results.iloc[
        selected_row - 1
    ]


    c1, c2 = st.columns(2)


    with c1:

        st.markdown(
            f"### 🎯 {selected['Activity']}"
        )


        st.write(
            f"Sample: **{selected_row}**"
        )


    with c2:

        confidence = float(
            selected["Confidence"]
        )


        st.progress(
            min(confidence / 100, 1.0)
        )


        st.write(
            f"Confidence: **{confidence:.2f}%**"
        )


    # ========================================================
    # RESULTS TABLE
    # ========================================================

    st.markdown("## 📋 Prediction Results")


    st.dataframe(
        results,
        use_container_width=True,
        height=400
    )


    # ========================================================
    # DOWNLOAD
    # ========================================================

    csv_data = results.to_csv(
        index=False
    )


    st.download_button(
        "⬇️ Download Prediction Results",
        data=csv_data,
        file_name="human_activity_predictions.csv",
        mime="text/csv",
        use_container_width=True
    )


    # ========================================================
    # AI EXPLANATION
    # ========================================================

    st.markdown("---")

    st.markdown("## 🤖 AI Agent Explanation")


    explanations = {

        "LAYING":
            "The sensor pattern is consistent with a lying-down posture.",

        "SITTING":
            "The sensor pattern is consistent with a seated posture.",

        "STANDING":
            "The sensor pattern is consistent with a standing posture.",

        "WALKING":
            "The sensor pattern shows movement characteristics consistent with walking.",

        "WALKING_DOWNSTAIRS":
            "The sensor pattern shows movement characteristics consistent with walking downstairs.",

        "WALKING_UPSTAIRS":
            "The sensor pattern shows movement characteristics consistent with walking upstairs."
    }


    st.info(
        explanations.get(
            most_common,
            "The AI model detected a human activity from the supplied sensor data."
        )
    )


# ============================================================
# ABOUT
# ============================================================

st.markdown("---")

st.markdown("## ℹ️ About the Project")


c1, c2 = st.columns(2)


with c1:

    st.markdown("""
    <div class="info-card">

    ### 🧠 Machine Learning Pipeline

    Sensor Data  
    ↓  
    Feature Processing  
    ↓  
    Random Forest  
    ↓  
    Activity Classification  
    ↓  
    AI Explanation

    </div>
    """, unsafe_allow_html=True)


with c2:

    st.markdown("""
    <div class="info-card">

    ### 🎯 Supported Activities

    • LAYING

    • SITTING

    • STANDING

    • WALKING

    • WALKING_UPSTAIRS

    • WALKING_DOWNSTAIRS

    </div>
    """, unsafe_allow_html=True)


# ============================================================
# FOOTER
# ============================================================

st.markdown("""
<div class="footer">

🤖 <b>Human Activity Recognition AI Agent</b>

<br><br>

Built with Python • Scikit-learn • Random Forest • Streamlit

</div>
""", unsafe_allow_html=True)