
import streamlit as st
from pathlib import Path
from transformers import pipeline
import pandas as pd
import html

# =====================================================
# CONFIGURATION
# =====================================================

ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT / "models" / "fake-news-detector"
DATASET_PATH = ROOT / "data" / "news_dataset.csv"

st.set_page_config(
    page_title="TRUTH AI | Fake News Detection",
    page_icon="📰",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# =====================================================
# SESSION STATE
# =====================================================

if "history" not in st.session_state:
    st.session_state.history = []

if "batch_results" not in st.session_state:
    st.session_state.batch_results = pd.DataFrame()

if "page" not in st.session_state:
    st.session_state.page = "Home"

# =====================================================
# CUSTOM CSS
# =====================================================

st.markdown("""
<style>

/* Main background */

.stApp {
    background: #080808;
    color: #F5F5F5;
}

header[data-testid="stHeader"] {
    background: transparent;
}

#MainMenu, footer {
    visibility: hidden;
}

.block-container {
    max-width: 1250px;
    padding-top: 1.5rem;
    padding-bottom: 3rem;
}

/* Header */

.brand {
    font-size: 34px;
    font-weight: 800;
    letter-spacing: 1px;
    color: #FFFFFF;
}

.brand span {
    color: #E31837;
}

.brand-sub {
    color: #BDBDBD;
    font-size: 14px;
}

.status {
    display: inline-block;
    padding: 9px 17px;
    border: 1px solid #555;
    border-radius: 30px;
    color: #EEEEEE;
    background: #151515;
    font-size: 13px;
}

/* Hero */

.hero {
    text-align: center;
    padding-top: 15px;
    padding-bottom: 12px;
}

.news-orb {
    height: 125px;
    width: 125px;
    margin: 5px auto 18px;
    border-radius: 50%;
    background: radial-gradient(
        circle at 35% 30%,
        #555,
        #202020 45%,
        #080808 75%
    );
    border: 1px solid #888;
    box-shadow: 0 0 20px #77777735,
                inset 0 0 20px #aaaaaa25;
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 55px;
}

.hero h1 {
    font-size: 42px;
    font-weight: 800;
    color: white;
    margin-bottom: 5px;
}

.hero h1 span {
    color: #E31837;
}

.hero p {
    color: #BBBBBB;
    font-size: 17px;
}

/* Input area */

div[data-testid="stTextArea"] textarea {
    background: #151515;
    color: #FFFFFF;
    border: 1px solid #777777;
    border-radius: 15px;
    font-size: 16px;
    padding: 18px;
}

div[data-testid="stTextArea"] textarea:focus {
    border: 1px solid #E31837;
    box-shadow: 0 0 10px #E3183730;
}

/* Buttons */

.stButton > button {
    border-radius: 12px;
    border: 1px solid #555555;
    background: #191919;
    color: white;
    min-height: 43px;
    transition: 0.2s;
}

.stButton > button:hover {
    border-color: #E31837;
    color: #FFFFFF;
    background: #242424;
}

/* Main analyze button */

div[data-testid="stButton"]:has(.analyze-marker)
button {
    background: #E31837;
    color: white;
    border: none;
    font-weight: 700;
    min-height: 50px;
}

div[data-testid="stButton"]:has(.analyze-marker)
button:hover {
    background: #BD102C;
    box-shadow: 0 0 12px #E3183755;
}

/* Metric cards */

.metric-card {
    background: #151515;
    border: 1px solid #454545;
    border-radius: 14px;
    padding: 18px 12px;
    text-align: center;
    min-height: 105px;
}

.metric-label {
    color: #BBBBBB;
    font-size: 13px;
}

.metric-value {
    color: #FFFFFF;
    font-size: 27px;
    font-weight: 800;
    margin-top: 5px;
}

.metric-value.red {
    color: #E31837;
}

/* Results */

.result-card {
    background: #171717;
    border: 1px solid #666;
    border-radius: 14px;
    padding: 22px;
    margin: 15px 0;
}

.result-fake {
    border-left: 4px solid #E31837;
}

.result-real {
    border-left: 4px solid #BBBBBB;
}

.section-heading {
    color: #FFFFFF;
    font-size: 23px;
    font-weight: 700;
    margin: 20px 0 12px;
}

div[data-testid="stSelectbox"] > div > div {
    background: #171717;
    color: white;
    border-color: #555;
}

div[data-testid="stFileUploader"] {
    background: #151515;
    border-radius: 12px;
}

.stProgress > div > div > div {
    background-color: #E31837;
}

</style>
""", unsafe_allow_html=True)


# =====================================================
# LOAD DISTILBERT MODEL
# =====================================================

@st.cache_resource
def load_model():
    return pipeline(
        "text-classification",
        model=str(MODEL_DIR),
        tokenizer=str(MODEL_DIR),
        device=-1
    )


if not MODEL_DIR.exists():
    st.error("Model folder not found. Check your models directory.")
    st.stop()

try:
    with st.spinner("Initializing TRUTH AI..."):
        model = load_model()

except Exception as e:
    st.error(f"Model loading failed: {e}")
    st.stop()


# =====================================================
# PREDICTION FUNCTION
# =====================================================

def classify_news(text):

    result = model(
        text,
        truncation=True,
        max_length=512
    )[0]

    raw_label = result["label"]
    label = raw_label.lower()
    confidence = float(result["score"]) * 100

    if "fake" in label:
        prediction = "FAKE"

    elif "real" in label:
        prediction = "REAL"

    else:
        prediction = "UNKNOWN"

    return {
        "news": text,
        "prediction": prediction,
        "confidence": confidence,
        "raw_label": raw_label
    }


# =====================================================
# STATISTICS
# =====================================================

def get_statistics():

    records = st.session_state.history

    total = len(records)

    real = sum(
        x["prediction"] == "REAL" for x in records
    )

    fake = sum(
        x["prediction"] == "FAKE" for x in records
    )

    avg = (
        sum(x["confidence"] for x in records) / total
        if total else 0
    )

    return total, real, fake, avg


# =====================================================
# HEADER
# =====================================================

header_left, header_right = st.columns([3, 1])

with header_left:

    st.markdown("""
    <div class="brand">
        🛡️ TRUTH <span>AI</span>
    </div>
    <div class="brand-sub">
        Fake News Detection & Analysis
    </div>
    """, unsafe_allow_html=True)

with header_right:

    st.markdown(
        '<div class="status">🟢 AI Engine Online</div>',
        unsafe_allow_html=True
    )


# =====================================================
# FEATURE NAVIGATION
# =====================================================

st.markdown("---")

page = st.selectbox(
    "Workspace",
    [
        "Home",
        "Batch Detection",
        "Analytics",
        "Analysis History",
        "Dataset Explorer",
        "Model Information"
    ],
    index=0,
    label_visibility="collapsed",
    key="workspace_navigation"
)

# =====================================================
# HOME DASHBOARD
# =====================================================

if page == "Home":

    st.markdown("""
    write a paragraph
    """, unsafe_allow_html=True)

    st.markdown("### News Detection")

    news_text = st.text_area(
        "News input",
        placeholder="Enter a news headline or full article to check its authenticity...",
        height=145,
        max_chars=512,
        label_visibility="collapsed",
        key="news_input"
    )

    col1, col2, col3 = st.columns([1, 1, 3])

    with col1:
        uploaded_file = st.file_uploader(
            "Attach text",
            type=["txt"],
            label_visibility="collapsed",
            key="news_file"
        )

    with col2:
        st.caption("Maximum 512 characters")

    with col3:
        st.markdown(
            '<span class="analyze-marker"></span>',
            unsafe_allow_html=True
        )

        analyze = st.button(
            "🔍 Analyze News",
            type="primary",
            use_container_width=True
        )

    if analyze:

        final_text = news_text.strip()

        if uploaded_file is not None and not final_text:
            try:
                final_text = uploaded_file.getvalue().decode("utf-8").strip()
            except UnicodeDecodeError:
                st.error("Please upload a valid UTF-8 text file.")
                final_text = ""

        if len(final_text) < 10:
            st.warning("Please enter at least 10 characters.")

        else:

            try:
                with st.spinner("Analyzing news with DistilBERT..."):

                    result = classify_news(final_text)

                st.session_state.history.append(result)

                if result["prediction"] == "FAKE":

                    st.markdown("""
                    <div class="result-card result-fake">
                        <h2 style="color:#E31837">
                            🚨 FAKE NEWS DETECTED
                        </h2>
                        <p>AI classification: FAKE</p>
                    </div>
                    """, unsafe_allow_html=True)

                elif result["prediction"] == "REAL":

                    st.markdown("""
                    <div class="result-card result-real">
                        <h2 style="color:#FFFFFF">
                            ✓ REAL NEWS PREDICTED
                        </h2>
                        <p>AI classification: REAL</p>
                    </div>
                    """, unsafe_allow_html=True)

                else:
                    st.warning(
                        f"Unrecognized model label: {result['raw_label']}"
                    )

                st.markdown("### Model Confidence")

                st.progress(result["confidence"] / 100)

                st.metric(
                    "Prediction Score",
                    f"{result['confidence']:.2f}%"
                )

                st.caption(
                    "This is an AI text-classification prediction, "
                    "not independent fact verification. "
                    "Always verify important claims using reliable sources."
                )

            except Exception as e:
                st.error(f"Prediction failed: {e}")

    # Statistics

    st.markdown("---")
    st.markdown("### Detection Statistics")

    total, real, fake, avg = get_statistics()

    c1, c2, c3, c4 = st.columns(4)

    metrics = [
        (c1, "Total News Analyzed", total, ""),
        (c2, "Real News", real, ""),
        (c3, "Fake News", fake, "red"),
        (c4, "Avg. Confidence", f"{avg:.2f}%", "")
    ]

    for col, label, value, color in metrics:

        with col:

            st.markdown(
                f"""
                <div class="metric-card">
                    <div class="metric-label">{label}</div>
                    <div class="metric-value {color}">
                        {value}
                    </div>
                </div>
                """,
                unsafe_allow_html=True
            )


# =====================================================
# BATCH DETECTION
# =====================================================

elif page == "Batch Detection":

    st.title("Batch News Detection")

    st.write(
        "Upload a CSV file containing multiple news articles."
    )

    file = st.file_uploader(
        "Upload CSV",
        type=["csv"]
    )

    if file is not None:

        try:
            df = pd.read_csv(file)

            st.write("Dataset Preview")
            st.dataframe(df.head(), use_container_width=True)

            text_columns = [
                c for c in df.columns
                if df[c].dtype == "object"
            ]

            if not text_columns:
                st.error("No text columns found.")
                st.stop()

            selected_column = st.selectbox(
                "Select news text column",
                text_columns
            )

            if st.button("Analyze All News"):

                results = []

                with st.spinner("Analyzing CSV records..."):

                    for text in df[selected_column].fillna(""):

                        if len(str(text).strip()) < 10:
                            results.append({
                                "prediction": "SKIPPED",
                                "confidence": 0.0
                            })
                            continue

                        prediction = classify_news(str(text))

                        results.append({
                            "prediction": prediction["prediction"],
                            "confidence": prediction["confidence"]
                        })

                        if prediction["prediction"] != "UNKNOWN":
                            st.session_state.history.append(prediction)

                output = df.copy()

                output["Prediction"] = [
                    x["prediction"] for x in results
                ]

                output["Confidence"] = [
                    round(x["confidence"], 2) for x in results
                ]

                st.session_state.batch_results = output

                st.success("Batch analysis completed!")

        except Exception as e:
            st.error(f"CSV error: {e}")

    if not st.session_state.batch_results.empty:

        st.dataframe(
            st.session_state.batch_results,
            use_container_width=True
        )

        st.download_button(
            "Download Analysis Report",
            data=st.session_state.batch_results.to_csv(index=False),
            file_name="truth_ai_report.csv",
            mime="text/csv"
        )


# =====================================================
# ANALYTICS
# =====================================================

elif page == "Analytics":

    st.title("Detection Analytics")

    total, real, fake, avg = get_statistics()

    a, b, c, d = st.columns(4)

    a.metric("Total Analyzed", total)
    b.metric("Real News", real)
    c.metric("Fake News", fake)
    d.metric("Average Confidence", f"{avg:.2f}%")

    if total:

        chart_data = pd.DataFrame({
            "Category": ["REAL", "FAKE"],
            "Count": [real, fake]
        }).set_index("Category")

        st.subheader("Real vs Fake Distribution")
        st.bar_chart(chart_data)

    else:
        st.info("Analyze news first to generate analytics.")


# =====================================================
# HISTORY
# =====================================================

elif page == "Analysis History":

    st.title("Analysis History")

    if st.session_state.history:

        history_df = pd.DataFrame(
            st.session_state.history
        )

        st.dataframe(
            history_df,
            use_container_width=True
        )

        if st.button("Clear Analysis History"):

            st.session_state.history = []
            st.rerun()

    else:
        st.info("No previous analysis available.")


# =====================================================
# DATASET EXPLORER
# =====================================================

elif page == "Dataset Explorer":

    st.title("Dataset Explorer")

    if DATASET_PATH.exists():

        try:
            dataset = pd.read_csv(DATASET_PATH)

            st.write("Dataset Preview")

            st.dataframe(
                dataset.head(100),
                use_container_width=True
            )

            col1, col2, col3 = st.columns(3)

            col1.metric("Total Records", len(dataset))
            col2.metric("Total Columns", len(dataset.columns))
            col3.metric(
                "Missing Values",
                int(dataset.isna().sum().sum())
            )

            st.subheader("Dataset Information")

            st.write(
                pd.DataFrame({
                    "Column": dataset.columns,
                    "Data Type": dataset.dtypes.astype(str).values,
                    "Missing Values": dataset.isna().sum().values
                })
            )

        except Exception as e:
            st.error(f"Dataset loading error: {e}")

    else:
        st.warning("news_dataset.csv was not found in the data folder.")


# =====================================================
# MODEL INFORMATION
# =====================================================

elif page == "Model Information":

    st.title("AI Model Information")

    st.markdown("""
    ### TRUTH AI Classification Engine

    **Architecture:** DistilBERT

    **Model Source:** Hugging Face

    **Task:** Text Classification

    **Language:** English

    **Classes:** REAL / FAKE (depending on model labels)

    **Maximum Input Length:** 512 tokens

    ### Model Workflow

    1. User submits a news headline or article.
    2. Tokenizer processes the text.
    3. DistilBERT extracts contextual representations.
    4. Classification head generates a prediction.
    5. TRUTH AI displays the result and model score.

    ### Important Limitation

    This system predicts text patterns learned during model
    training. It does not independently verify news sources,
    facts or events. Predictions can be incorrect.
    """)

    st.success("Model loaded successfully and ready for inference.")

