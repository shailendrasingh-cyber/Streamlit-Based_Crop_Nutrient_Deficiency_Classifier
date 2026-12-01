import os

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import numpy as np
from tensorflow import keras
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import Pipeline
from keras.preprocessing import image
from PIL import Image
import streamlit as st


st.set_page_config(
    page_title="NutriScan | Crop Health",
    page_icon="🌱",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_resource
def initialize_pipeline():
    model = keras.models.load_model("weights.hdf5", compile=False)
    model.compile(
        optimizer="adam",
        loss=keras.losses.CategoricalCrossentropy(
            reduction="sum_over_batch_size"
        ),
        metrics=["accuracy"],
    )

    class Preprocessor(BaseEstimator, TransformerMixin):
        def fit(self, X, y=None):
            return self

        def transform(self, X):
            img_array = image.img_to_array(X)
            return np.expand_dims(img_array, axis=0)

    class Predictor(BaseEstimator, TransformerMixin):
        def __init__(self, model):
            self.model = model

        def fit(self, X, y=None):
            return self

        def predict(self, X):
            probabilities = self.model.predict(X)
            classes = [
                "P_Deficiency",
                "Healthy",
                "N_Deficiency",
                "K_Deficiency",
            ]
            return classes[np.argmax(probabilities)]

    return Pipeline(
        [
            ("preprocessor", Preprocessor()),
            ("predictor", Predictor(model)),
        ]
    )


def make_prediction(pipeline, img):
    img = img.convert("RGB").resize((224, 224))
    return pipeline.predict(img)


def apply_styles():
    st.markdown(
        """
        <style>
        :root {
            --green-900: #173c2c;
            --green-700: #2f6948;
            --green-100: #eaf2e9;
            --ink: #1d2922;
            --muted: #68746d;
            --primary-color: #2f6948;
            --background-color: #f5f7f3;
            --secondary-background-color: #ffffff;
            --text-color: #1d2922;
        }
        .stApp {
            background: #f5f7f3;
            color: var(--ink);
        }
        [data-testid="stHeader"] {
            background: rgba(245, 247, 243, 0.9);
        }
        [data-testid="stSidebar"] {
            background: #ffffff;
            border-right: 1px solid #e8ece6;
        }
        [data-testid="stSidebar"] > div:first-child {
            padding-top: 1.4rem;
        }
        [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p,
        [data-testid="stSidebar"] [data-testid="stCaptionContainer"],
        [data-testid="stSidebar"] [data-testid="stRadio"] label,
        [data-testid="stSidebar"] [data-testid="stRadio"] label p {
            color: var(--ink) !important;
        }
        [data-testid="stCaptionContainer"] {
            color: var(--muted) !important;
        }
        [data-testid="stRadio"] label,
        [data-testid="stRadio"] label p {
            color: var(--ink) !important;
        }
        [data-testid="stFileUploaderDropzone"] {
            background: #f8faf7 !important;
            border: 1px dashed #bdc9bc !important;
            border-radius: 0.9rem;
        }
        [data-testid="stFileUploaderDropzone"] * {
            color: var(--ink) !important;
        }
        [data-testid="stFileUploaderDropzone"] small {
            color: var(--muted) !important;
        }
        [data-testid="stFileUploaderDropzone"] button {
            background: #ffffff !important;
            border: 1px solid #dfe6dc !important;
            color: var(--green-900) !important;
        }
        [data-testid="stAlert"] {
            background: #edf4ed;
            border: 1px solid #dce8dc;
            border-radius: 0.85rem;
            color: var(--green-900);
        }
        [data-testid="stAlert"] p {
            color: var(--green-900) !important;
        }
        .block-container {
            max-width: 1280px;
            padding-top: 2rem;
            padding-bottom: 3rem;
        }
        .brand-lockup {
            display: flex;
            align-items: center;
            gap: 0.65rem;
            color: var(--green-900);
            font-size: 1.35rem;
            font-weight: 750;
            letter-spacing: -0.04em;
            margin: 0.25rem 0 0.2rem;
        }
        .brand-mark {
            display: inline-flex;
            width: 2.2rem;
            height: 2.2rem;
            align-items: center;
            justify-content: center;
            border-radius: 0.75rem;
            background: var(--green-100);
            color: var(--green-700);
            font-size: 1.15rem;
        }
        .eyebrow {
            color: var(--green-700);
            font-size: 0.76rem;
            font-weight: 750;
            letter-spacing: 0.12em;
            text-transform: uppercase;
        }
        .hero-title {
            color: var(--green-900);
            font-size: clamp(2.2rem, 4vw, 3.65rem);
            font-weight: 760;
            letter-spacing: -0.055em;
            line-height: 1.06;
            margin: 0.65rem 0 1rem;
        }
        .hero-copy {
            color: var(--muted);
            font-size: 1.08rem;
            line-height: 1.7;
            max-width: 40rem;
        }
        .section-copy {
            color: var(--muted);
            margin-top: -0.55rem;
        }
        [data-testid="stImage"] img {
            border-radius: 1rem;
        }
        [data-testid="stVerticalBlockBorderWrapper"] {
            background: #ffffff;
            border-color: #e6ebe4;
            border-radius: 1.15rem;
        }
        [data-testid="stMetric"] {
            background: #ffffff;
            border: 1px solid #e6ebe4;
            border-radius: 1rem;
            padding: 1rem 1.15rem;
        }
        div.stButton > button[kind="primary"] {
            background: var(--green-700);
            border: 1px solid var(--green-700);
            border-radius: 0.7rem;
            color: #ffffff;
            font-weight: 650;
            min-height: 2.9rem;
        }
        div.stButton > button[kind="primary"]:hover {
            background: var(--green-900);
            border-color: var(--green-900);
            color: #ffffff;
        }
        div.stButton > button {
            border-radius: 0.7rem;
        }
        [data-testid="stExpander"] {
            background: #ffffff;
            border: 1px solid #e6ebe4;
            border-radius: 0.9rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def set_navigation(page):
    st.session_state["navigation"] = page


def render_overview():
    with st.container(border=True):
        copy, photo = st.columns([1.15, 0.85], gap="large")
        with copy:
            st.markdown(
                '<div class="eyebrow">AI-assisted crop health screening</div>',
                unsafe_allow_html=True,
            )
            st.markdown(
                '<h1 class="hero-title">See the signs.<br>Support healthier crops.</h1>',
                unsafe_allow_html=True,
            )
            st.markdown(
                '<p class="hero-copy">A simple way to screen a leaf photo for '
                "common nutrient deficiencies and get a clearer starting point "
                'for your next field check.</p>',
                unsafe_allow_html=True,
            )
            st.button(
                "Start a diagnosis",
                type="primary",
                on_click=set_navigation,
                args=("Diagnose",),
            )
            st.caption("For an initial visual screening — not a substitute for soil testing.")
        with photo:
            st.image("ig.jpg", use_container_width=True)

    st.markdown("")
    st.markdown("### A clearer first step")
    st.markdown(
        '<p class="section-copy">From a field photo to a useful conversation '
        "about crop care.</p>",
        unsafe_allow_html=True,
    )
    cards = st.columns(3, gap="medium")
    steps = [
        ("01", "Capture a leaf", "Upload a clear photo or take one with your camera."),
        ("02", "Review the result", "See which of four crop-health classes best matches the image."),
        ("03", "Explore next steps", "Use the field guide as a starting point for further checks."),
    ]
    for column, (number, title, description) in zip(cards, steps):
        with column:
            with st.container(border=True):
                st.markdown(
                    f'<div class="eyebrow">{number} / THE PROCESS</div>',
                    unsafe_allow_html=True,
                )
                st.markdown(f"#### {title}")
                st.markdown(f'<p class="section-copy">{description}</p>', unsafe_allow_html=True)

    st.markdown("")
    st.info(
        "A model result is a screening signal. Confirm suspected deficiencies "
        "with local expertise or soil and plant testing before making input decisions."
    )


def render_diagnosis():
    st.markdown(
        '<div class="eyebrow">Image screening</div>',
        unsafe_allow_html=True,
    )
    st.title("Diagnose a crop")
    st.markdown(
        '<p class="section-copy">Choose a clear, well-lit image of the plant '
        "you want to check.</p>",
        unsafe_allow_html=True,
    )

    with st.container(border=True):
        input_column, preview_column = st.columns([1, 1], gap="large")
        with input_column:
            st.markdown("#### 1. Add a photo")
            source = st.radio(
                "Choose an image source",
                ["Upload a photo", "Use camera"],
                horizontal=True,
                label_visibility="collapsed",
            )
            if source == "Upload a photo":
                image_file = st.file_uploader(
                    "Choose a leaf image",
                    type=["png", "jpg", "jpeg"],
                    label_visibility="collapsed",
                )
            else:
                image_file = st.camera_input(
                    "Take a photo",
                    label_visibility="collapsed",
                )
            st.caption("PNG or JPG · A close-up of the leaf works best.")

        with preview_column:
            st.markdown("#### 2. Review and analyze")
            img = Image.open(image_file).convert("RGB") if image_file else None
            if img is not None:
                st.image(img, caption="Ready for screening", use_container_width=True)
            else:
                st.info("Your image preview will appear here.")
            analyze = st.button(
                "Analyze crop",
                type="primary",
                disabled=img is None,
                use_container_width=True,
            )

    if analyze and img is not None:
        with st.spinner("Reviewing the image..."):
            pipeline = initialize_pipeline()
            prediction = make_prediction(pipeline, img)

        labels = {
            "P_Deficiency": "Phosphorus deficiency",
            "Healthy": "Healthy plant",
            "N_Deficiency": "Nitrogen deficiency",
            "K_Deficiency": "Potassium deficiency",
        }
        st.markdown("")
        st.success(f"Screening result: **{labels.get(prediction, prediction)}**")
        st.caption(
            "Use this result as an initial indicator. Other plant stresses can "
            "look similar; confirm before taking action."
        )


def render_field_guide():
    st.markdown(
        '<div class="eyebrow">Learn and act thoughtfully</div>',
        unsafe_allow_html=True,
    )
    st.title("Crop health field guide")
    st.markdown(
        '<p class="section-copy">Explore the screening categories and use '
        "these notes as a starting point for a closer assessment.</p>",
        unsafe_allow_html=True,
    )
    st.info(
        "Leaf symptoms can have more than one cause. Consider crop stage, "
        "growing conditions, and soil or plant testing before applying nutrients."
    )

    guides = [
        (
            "Phosphorus deficiency",
            "पौधों की फॉस्फोरस कमी को दूर करने के लिए, पीएच समायोजन, फास्फोरस युक्त पोषण, सही तापमान, और अनुपात का ध्यान रखने के साथ पौधों की स्वस्थता को सुनिश्चित करने के लिए सुपरफॉस्फेट, बोन मील, रॉक फॉस्फेट, और ट्रिपल सुपरफॉस्फेट जैसे फॉस्फोरस-युक्त उर्वरकों का उपयोग करें।",
        ),
        (
            "Nitrogen deficiency",
            "अगर पौधों में अजेयक्त नाइट्रोजन (N) की कमी हो, तो पौधों की स्वस्थता को सुनिश्चित करने के लिए निम्नलिखित कदम उठाएं: पीएच समायोजन, नाइट्रोजन-युक्त पोषण, सही तापमान, और अनुपात के साथ सुपरफोस्फेट, यूरिया, निट्रेट नाइट्रोजन, और गुआनो पोषणीय उर्वरकों का उपयोग करें।",
        ),
        (
            "Potassium deficiency",
            "जब पौधों में पोटैशियम (K) की कमी हो, तो पौधों की स्वस्थता को सुनिश्चित करने के लिए निम्नलिखित कदम उठाएं: पीएच समायोजन, पोटैशियम-युक्त पोषण, सही तापमान, और अनुपात के साथ पोटैशियम सल्फेट, पोटैशियम नाइट्रेट, और वर्मी कम्पोस्ट जैसे पोटैशियम-युक्त उर्वरकों का उपयोग करें।",
        ),
        (
            "Healthy plant",
            "आपकी पौधों की सेहतबख्शियों को देखकर यह साबित होता है कि आप एक माहिर किसान हैं, और आपके प्यार और मेहनत से पौधों को स्वस्थ रखने का परिणाम यह है। आपका सफल होने का सबूत!.",
        ),
    ]
    for title, description in guides:
        with st.expander(title):
            st.write(description)


def main():
    apply_styles()
    with st.sidebar:
        st.markdown(
            '<div class="brand-lockup"><span class="brand-mark">N</span>'
            "NutriScan</div>",
            unsafe_allow_html=True,
        )
        st.caption("CROP HEALTH INSIGHTS")
        st.divider()
        st.radio(
            "Navigate",
            ["Overview", "Diagnose", "Field guide"],
            key="navigation",
            label_visibility="collapsed",
        )
        st.divider()
        st.markdown("**A better-informed next step.**")
        st.caption(
            "Screen a leaf image, then use the result to guide further checks."
        )

    page = st.session_state["navigation"]
    if page == "Overview":
        render_overview()
    elif page == "Diagnose":
        render_diagnosis()
    else:
        render_field_guide()

    st.markdown("")
    st.caption("NutriScan · Crop health screening")


if __name__ == "__main__":
    main()
