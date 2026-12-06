import os
import re
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go

# -----------------------------------------------------------------------------
# PAGE CONFIGURATION
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="Movie Sentiment Analyzer",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# -----------------------------------------------------------------------------
# CUSTOM CSS (CINEMATIC SLATE & TEAL THEME + GLASSMORPHISM)
# -----------------------------------------------------------------------------
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

    html, body, [class*="css"] {
        font-family: 'Plus Jakarta Sans', sans-serif;
    }

    /* Hide default Streamlit branding & menu */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header[data-testid="stHeader"] {background: transparent;}

    /* Main Container Padding */
    .block-container {
        padding-top: 2rem;
        padding-bottom: 3rem;
        max-width: 1120px;
    }

    /* Hero Banner */
    .hero-card {
        background: linear-gradient(135deg, #0F172A 0%, #1E293B 55%, #0F766E 100%);
        border: 1px solid rgba(45, 212, 191, 0.28);
        border-radius: 20px;
        padding: 2.2rem 2.5rem;
        margin-bottom: 1.8rem;
        box-shadow: 0 18px 40px rgba(15, 23, 42, 0.25);
        color: #F8FAFC;
    }
    .hero-badge {
        display: inline-block;
        background: rgba(45, 212, 191, 0.16);
        color: #5EEAD4;
        border: 1px solid rgba(94, 234, 212, 0.35);
        padding: 0.28rem 0.85rem;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 700;
        letter-spacing: 0.06em;
        text-transform: uppercase;
        margin-bottom: 0.85rem;
    }
    .hero-title {
        font-size: 2.25rem;
        font-weight: 800;
        margin: 0 0 0.45rem 0;
        letter-spacing: -0.02em;
        color: #FFFFFF;
    }
    .hero-sub {
        font-size: 1.02rem;
        color: #CBD5E1;
        margin: 0;
        max-width: 720px;
        line-height: 1.55;
    }

    /* Section Cards */
    .glass-card {
        background: rgba(148, 163, 184, 0.07);
        border: 1px solid rgba(148, 163, 184, 0.22);
        border-radius: 16px;
        padding: 1.5rem;
        margin-bottom: 1.2rem;
        backdrop-filter: blur(10px);
    }

    /* Result Banner Positive */
    .res-positive {
        background: linear-gradient(135deg, rgba(16, 185, 129, 0.16), rgba(5, 150, 105, 0.08));
        border: 1.5px solid #10B981;
        border-radius: 16px;
        padding: 1.5rem;
        text-align: center;
    }
    .res-positive h2 {
        color: #10B981;
        margin: 0 0 0.35rem 0;
        font-size: 1.75rem;
        font-weight: 800;
    }

    /* Result Banner Negative */
    .res-negative {
        background: linear-gradient(135deg, rgba(244, 63, 94, 0.16), rgba(225, 29, 72, 0.08));
        border: 1.5px solid #F43F5E;
        border-radius: 16px;
        padding: 1.5rem;
        text-align: center;
    }
    .res-negative h2 {
        color: #F43F5E;
        margin: 0 0 0.35rem 0;
        font-size: 1.75rem;
        font-weight: 800;
    }

    /* Token Pills */
    .token-pill-pos {
        display: inline-block;
        background: rgba(16, 185, 129, 0.15);
        color: #10B981;
        border: 1px solid rgba(16, 185, 129, 0.35);
        padding: 0.25rem 0.65rem;
        border-radius: 8px;
        font-size: 0.82rem;
        font-weight: 600;
        margin: 0.2rem;
    }
    .token-pill-neg {
        display: inline-block;
        background: rgba(244, 63, 94, 0.15);
        color: #F43F5E;
        border: 1px solid rgba(244, 63, 94, 0.35);
        padding: 0.25rem 0.65rem;
        border-radius: 8px;
        font-size: 0.82rem;
        font-weight: 600;
        margin: 0.2rem;
    }

    /* Primary Button Styling */
    div.stButton > button[kind="primary"] {
        background: linear-gradient(90deg, #0D9488 0%, #0284C7 100%);
        color: white;
        border: none;
        border-radius: 12px;
        padding: 0.65rem 1.4rem;
        font-weight: 700;
        font-size: 1rem;
        letter-spacing: 0.01em;
        box-shadow: 0 8px 20px rgba(13, 148, 136, 0.28);
        transition: all 0.2s ease;
    }
    div.stButton > button[kind="primary"]:hover {
        transform: translateY(-1px);
        box-shadow: 0 12px 24px rgba(13, 148, 136, 0.38);
    }

    /* Tab Styling */
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
        background-color: rgba(148, 163, 184, 0.08);
        padding: 6px;
        border-radius: 12px;
    }
    .stTabs [data-baseweb="tab"] {
        border-radius: 8px;
        padding: 8px 18px;
        font-weight: 600;
    }
</style>
""", unsafe_allow_html=True)

# -----------------------------------------------------------------------------
# LOAD ARTIFACTS (DICTIONARY WITH 'model' & 'vectorizer')
# -----------------------------------------------------------------------------
@st.cache_resource
def load_artifacts():
    possible_files = [f for f in os.listdir(".") if f.endswith(".pkl")]
    preferred = ["sentiment_model.pkl", "model.pkl", "logistic_model.pkl", "imdb_model.pkl"]
    model_path = None
    for name in preferred:
        if name in possible_files:
            model_path = name
            break
    if model_path is None and possible_files:
        model_path = possible_files[0]

    if model_path is None:
        return None, None, "No .pkl file found in the app directory."

    try:
        bundle = joblib.load(model_path)
        if isinstance(bundle, dict) and "model" in bundle and "vectorizer" in bundle:
            return bundle["model"], bundle["vectorizer"], model_path
        return None, None, f"Loaded {model_path}, but expected keys 'model' and 'vectorizer'."
    except Exception as e:
        return None, None, f"Error loading {model_path}: {str(e)}"


def clean_review_text(text: str) -> str:
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"[^a-zA-Z0-9\s]", "", text)
    return text.lower().strip()


def make_gauge_chart(prob_positive: float):
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=round(prob_positive * 100, 1),
        number={"suffix": "%", "font": {"size": 36, "weight": "bold"}},
        title={"text": "Positive Sentiment Score", "font": {"size": 15}},
        gauge={
            "axis": {"range": [0, 100], "tickwidth": 1},
            "bar": {"color": "#10B981" if prob_positive >= 0.5 else "#F43F5E"},
            "bgcolor": "rgba(148, 163, 184, 0.12)",
            "borderwidth": 0,
            "steps": [
                {"range": [0, 40], "color": "rgba(244, 63, 94, 0.18)"},
                {"range": [40, 60], "color": "rgba(245, 158, 11, 0.18)"},
                {"range": [60, 100], "color": "rgba(16, 185, 129, 0.18)"}
            ],
            "threshold": {
                "line": {"color": "#38BDF8", "width": 3},
                "thickness": 0.8,
                "value": 50
            }
        }
    ))
    fig.update_layout(
        height=240,
        margin=dict(l=20, r=20, t=40, b=10),
        paper_bgcolor="rgba(0,0,0,0)",
        font={"family": "Plus Jakarta Sans"}
    )
    return fig


# -----------------------------------------------------------------------------
# HEADER HERO SECTION
# -----------------------------------------------------------------------------
st.markdown("""
<div class="hero-card">
    <div class="hero-badge">NLP Sentiment Intelligence • Logistic Regression + TF-IDF</div>
    <h1 class="hero-title">Movie Review Sentiment Analyzer</h1>
    <p class="hero-sub">
        Analyze audience reviews in real time using a 5,000-feature TF-IDF vectorizer and L2-regularized 
        Logistic Regression classifier trained on IMDB movie critiques.
    </p>
</div>
""", unsafe_allow_html=True)

model, vectorizer, status_info = load_artifacts()

if model is None or vectorizer is None:
    st.error(f"⚠️ Model Initialization Issue: {status_info}")
    st.info("Place your `.pkl` file in the same folder as `app.py` and refresh the page.")
    st.stop()

# -----------------------------------------------------------------------------
# NAVIGATION TABS
# -----------------------------------------------------------------------------
tab_predict, tab_batch, tab_insights = st.tabs([
    "🎯 Live Review Predictor",
    "📂 Batch CSV Analyzer",
    "📊 Model Architecture & Top Keywords"
])

# =============================================================================
# TAB 1: LIVE REVIEW PREDICTOR
# =============================================================================
with tab_predict:
    col_input, col_output = st.columns([1.25, 1], gap="large")

    with col_input:
        st.markdown("### ✍️ Enter Movie Review")

        preset_col1, preset_col2, preset_col3 = st.columns(3)
        if "review_input" not in st.session_state:
            st.session_state.review_input = ""

        if preset_col1.button("🌟 Positive Sample", use_container_width=True):
            st.session_state.review_input = (
                "An absolute masterpiece of modern cinema! The cinematography was breathtaking, "
                "the acting felt completely authentic, and the storyline kept me hooked until the final frame."
            )
        if preset_col2.button("💔 Negative Sample", use_container_width=True):
            st.session_state.review_input = (
                "A complete waste of time and budget. The plot was predictable, the dialogue felt "
                "painfully cheesy, and even the talented cast couldn't save this boring mess."
            )
        if preset_col3.button("🧹 Clear Text", use_container_width=True):
            st.session_state.review_input = ""

        user_text = st.text_area(
            label="Review Text",
            value=st.session_state.review_input,
            height=200,
            placeholder="Type or paste a movie review here to analyze its sentiment...",
            label_visibility="collapsed"
        )

        cleaned_preview = clean_review_text(user_text)
        word_count = len(cleaned_preview.split()) if cleaned_preview else 0
        vocab = vectorizer.vocabulary_
        matched_words = [w for w in cleaned_preview.split() if w in vocab]

        m1, m2, m3 = st.columns(3)
        m1.metric("Word Count", word_count)
        m2.metric("Recognized Vocab Tokens", len(set(matched_words)))
        m3.metric("Vocab Coverage", f"{(len(matched_words)/word_count*100):.0f}%" if word_count > 0 else "0%")

        predict_btn = st.button("🚀 Analyze Sentiment", type="primary", use_container_width=True)

    with col_output:
        st.markdown("### 🔍 Prediction Result")
        if predict_btn:
            if not cleaned_preview:
                st.warning("Please enter a movie review before clicking Analyze Sentiment.")
            else:
                vec = vectorizer.transform([cleaned_preview])
                pred_label = model.predict(vec)[0]
                probs = model.predict_proba(vec)[0]
                classes = list(model.classes_)

                pos_idx = classes.index("positive") if "positive" in classes else 1
                neg_idx = classes.index("negative") if "negative" in classes else 0

                prob_pos = float(probs[pos_idx])
                prob_neg = float(probs[neg_idx])
                is_positive = str(pred_label).lower() == "positive"

                if is_positive:
                    st.markdown(f"""
                    <div class="res-positive">
                        <h2>POSITIVE REVIEW 🌟</h2>
                        <p style="margin:0; font-weight:600;">Confidence: {prob_pos*100:.2f}%</p>
                    </div>
                    """, unsafe_allow_html=True)
                else:
                    st.markdown(f"""
                    <div class="res-negative">
                        <h2>NEGATIVE REVIEW 👎</h2>
                        <p style="margin:0; font-weight:600;">Confidence: {prob_neg*100:.2f}%</p>
                    </div>
                    """, unsafe_allow_html=True)

                st.plotly_chart(make_gauge_chart(prob_pos), use_container_width=True)

                coefs = model.coef_[0]
                token_impacts = {}
                for word in set(matched_words):
                    idx = vocab[word]
                    tfidf_val = vec[0, idx]
                    token_impacts[word] = tfidf_val * coefs[idx]

                if token_impacts:
                    sorted_impacts = sorted(token_impacts.items(), key=lambda x: x[1], reverse=True)
                    pos_drivers = [w for w, score in sorted_impacts if score > 0][:6]
                    neg_drivers = [w for w, score in sorted_impacts[::-1] if score < 0][:6]

                    st.markdown("**Key Influential Words Detected:**")
                    pills_html = ""
                    for w in pos_drivers:
                        pills_html += f'<span class="token-pill-pos">+{w}</span>'
                    for w in neg_drivers:
                        pills_html += f'<span class="token-pill-neg">-{w}</span>'
                    st.markdown(pills_html, unsafe_allow_html=True)
        else:
            st.markdown("""
            <div class="glass-card" style="text-align:center; padding: 3.2rem 1.5rem;">
                <p style="font-size: 2.4rem; margin-bottom: 0.5rem;">🎞️</p>
                <h4 style="margin-bottom: 0.4rem;">Ready for Analysis</h4>
                <p style="opacity: 0.78; font-size: 0.92rem; margin: 0;">
                    Enter a review on the left or pick a sample preset, then click <b>Analyze Sentiment</b>.
                </p>
            </div>
            """, unsafe_allow_html=True)

# =============================================================================
# TAB 2: BATCH CSV ANALYZER
# =============================================================================
with tab_batch:
    st.markdown("### 📂 Bulk Review Sentiment Scoring")
    st.write("Upload a CSV file containing movie reviews to classify hundreds of rows at once.")

    uploaded_csv = st.file_uploader("Upload CSV File", type=["csv"])
    if uploaded_csv is not None:
        df_batch = pd.read_csv(uploaded_csv)
        st.write(f"Loaded **{len(df_batch):,}** rows and **{len(df_batch.columns)}** columns.")

        text_cols = [c for c in df_batch.columns if df_batch[c].dtype == "object"]
        if not text_cols:
            st.error("No text columns found in the uploaded CSV.")
        else:
            target_col = st.selectbox("Select the column containing review text:", text_cols)
            if st.button("⚡ Run Batch Prediction", type="primary"):
                cleaned_series = df_batch[target_col].fillna("").astype(str).apply(clean_review_text)
                X_batch = vectorizer.transform(cleaned_series)
                preds = model.predict(X_batch)
                probs = model.predict_proba(X_batch)

                classes = list(model.classes_)
                pos_idx = classes.index("positive") if "positive" in classes else 1

                df_result = df_batch.copy()
                df_result["Predicted_Sentiment"] = preds
                df_result["Positive_Probability"] = np.round(probs[:, pos_idx] * 100, 2)

                pos_count = int((df_result["Predicted_Sentiment"] == "positive").sum())
                neg_count = int((df_result["Predicted_Sentiment"] == "negative").sum())

                b1, b2, b3 = st.columns(3)
                b1.metric("Total Analyzed", f"{len(df_result):,}")
                b2.metric("Positive Reviews", f"{pos_count:,}", f"{pos_count/len(df_result)*100:.1f}%")
                b3.metric("Negative Reviews", f"{neg_count:,}", f"{neg_count/len(df_result)*100:.1f}%")

                st.dataframe(df_result.head(50), use_container_width=True)

                csv_export = df_result.to_csv(index=False).encode("utf-8")
                st.download_button(
                    label="📥 Download Full Predictions CSV",
                    data=csv_export,
                    file_name="sentiment_predictions.csv",
                    mime="text/csv",
                    type="primary"
                )

# =============================================================================
# TAB 3: MODEL INSIGHTS & FEATURE WEIGHTS
# =============================================================================
with tab_insights:
    st.markdown("### ⚙️ Serialized Model Specifications")
    s1, s2, s3, s4 = st.columns(4)
    s1.metric("Algorithm", "Logistic Regression")
    s2.metric("Regularization", f"L2 (C={model.C})")
    s3.metric("TF-IDF Features", f"{model.n_features_in_:,}")
    s4.metric("Target Classes", "2 (Positive / Negative)")

    st.markdown("---")
    st.markdown("### 🏆 Top Learned Sentiment Keywords (Model Coefficients)")

    feature_names = np.array(vectorizer.get_feature_names_out())
    coefs = model.coef_[0]

    top_pos_idx = np.argsort(coefs)[-12:][::-1]
    top_neg_idx = np.argsort(coefs)[:12]

    c_pos, c_neg = st.columns(2, gap="large")
    with c_pos:
        st.markdown("#### 🌟 Strongest Positive Indicators")
        df_pos = pd.DataFrame({
            "Keyword": feature_names[top_pos_idx],
            "Log-Odds Weight": np.round(coefs[top_pos_idx], 4)
        })
        st.dataframe(df_pos, use_container_width=True, hide_index=True)

    with c_neg:
        st.markdown("#### 👎 Strongest Negative Indicators")
        df_neg = pd.DataFrame({
            "Keyword": feature_names[top_neg_idx],
            "Log-Odds Weight": np.round(coefs[top_neg_idx], 4)
        })
        st.dataframe(df_neg, use_container_width=True, hide_index=True)