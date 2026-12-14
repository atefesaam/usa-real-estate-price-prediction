"""
ESTATE / USA — Luxury Editorial Real Estate Valuation Web Application.

Visual redesign preserving the validated prediction engine in src/predictor.py
without loading training/test datasets at runtime or altering model behavior.
"""

from __future__ import annotations

import base64
import datetime
import html
import re
import sys
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

# Allow `streamlit run app/app.py` from the repo root: put the repo root on sys.path
# so the `src` package (one level up from this file) is importable.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.predictor import (
    ArtifactNotFoundError,
    InputValidationError,
    PredictorError,
    RAW_INPUT_COLUMNS,
    load_artifacts,
    load_model,
    predict_price,
)

APP_DIR = Path(__file__).resolve().parent
HERO_IMAGE_PATH = APP_DIR / "assets" / "hero_residence.jpg"

_ZIP_INPUT_RE = re.compile(r"^\d{1,5}(?:-\d{4})?$")
_BROKER_INPUT_RE = re.compile(r"^\d+$")

PROPERTY_TYPE_RESIDENTIAL = "Residential Property"
PROPERTY_TYPE_LAND = "Vacant Land"

STATUS_LABELS = {
    "for_sale": "For Sale",
    "ready_to_build": "Ready to Build",
    "sold": "Sold",
}

st.set_page_config(
    page_title="ESTATE / USA — Property Valuation",
    layout="wide",
    initial_sidebar_state="collapsed",
)


@st.cache_resource(show_spinner="Preparing valuation service...")
def get_inference_resources() -> tuple[Any, dict[str, Any]]:
    """Load and cache the trained LightGBM model and preprocessing artifacts."""
    model = load_model()
    artifacts = load_artifacts()
    return model, artifacts


@st.cache_data(show_spinner=False)
def load_hero_image_data_uri() -> str | None:
    """Read local hero photograph as a base64 data URI, returning None if unavailable."""
    try:
        if not HERO_IMAGE_PATH.is_file():
            return None
        raw = HERO_IMAGE_PATH.read_bytes()
        if not raw:
            return None
        encoded = base64.b64encode(raw).decode("ascii")
        return f"data:image/jpeg;base64,{encoded}"
    except OSError:
        return None


def _set_property_type(value: str) -> None:
    st.session_state["property_type"] = value


def _inject_styles() -> None:
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Cormorant+Garamond:ital,wght@0,500;0,600;0,700;1,500&family=Plus+Jakarta+Sans:wght@400;500;600;700&display=swap');

        html {
            scroll-behavior: smooth;
        }
        .stApp {
            background-color: #F7F5EF;
            color: #252923;
            font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, 'Helvetica Neue', Arial, sans-serif;
        }
        [data-testid="stSidebar"],
        [data-testid="collapsedControl"] {
            display: none !important;
        }
        header[data-testid="stHeader"] {
            background: rgba(247, 245, 239, 0.85);
            backdrop-filter: blur(6px);
        }
        .block-container {
            max-width: 1240px;
            padding-top: 1.5rem;
            padding-bottom: 4rem;
            padding-left: 3rem;
            padding-right: 3rem;
        }
        @media (max-width: 900px) {
            .block-container {
                padding-top: 1rem;
                padding-left: 1.15rem;
                padding-right: 1.15rem;
            }
        }
        /* Wider desktop canvas: on a large screen the 1240px column left a lot
           of dead space on both sides. Give it more room without stretching to
           the edges; the tablet and mobile rules above are untouched. */
        @media (min-width: 1200px) {
            .block-container {
                max-width: 1400px;
                padding-left: 2.5rem;
                padding-right: 2.5rem;
            }
        }

        /* Editorial Top Navigation Bar */
        .editorial-nav {
            display: flex;
            align-items: center;
            justify-content: space-between;
            flex-wrap: wrap;
            gap: 1rem;
            padding: 0.75rem 0 1.25rem 0;
            border-bottom: 1px solid #D8CDBB;
            margin-bottom: 2.5rem;
        }
        .nav-brand-group {
            display: flex;
            align-items: baseline;
            gap: 1rem;
            flex-wrap: wrap;
        }
        .nav-brand {
            font-family: 'Cormorant Garamond', Georgia, 'Times New Roman', serif;
            font-size: 1.45rem;
            font-weight: 600;
            letter-spacing: 0.14em;
            color: #252923;
        }
        .nav-descriptor {
            font-size: 0.72rem;
            font-weight: 600;
            letter-spacing: 0.18em;
            color: #78816A;
            text-transform: uppercase;
        }
        .nav-links {
            display: flex;
            align-items: center;
            gap: 2rem;
        }
        .nav-links a {
            font-size: 0.76rem;
            font-weight: 600;
            letter-spacing: 0.16em;
            text-transform: uppercase;
            color: #252923;
            text-decoration: none;
            padding-bottom: 0.2rem;
            border-bottom: 1px solid transparent;
            transition: color 0.2s ease, border-color 0.2s ease;
        }
        .nav-links a:hover {
            color: #78816A;
            border-bottom-color: #78816A;
        }

        /* Editorial Hero Composition */
        .hero-grid {
            display: grid;
            grid-template-columns: 1fr 1.12fr;
            gap: 3rem;
            align-items: center;
            padding-bottom: 3rem;
            border-bottom: 1px solid #D8CDBB;
            margin-bottom: 3rem;
        }
        @media (max-width: 960px) {
            .hero-grid {
                grid-template-columns: 1fr;
                gap: 2rem;
                padding-bottom: 2.25rem;
                margin-bottom: 2.25rem;
            }
        }
        .hero-eyebrow {
            font-size: 0.76rem;
            font-weight: 600;
            letter-spacing: 0.2em;
            text-transform: uppercase;
            color: #78816A;
            margin-bottom: 1.1rem;
        }
        .hero-headline {
            font-family: 'Cormorant Garamond', Georgia, 'Times New Roman', serif;
            font-size: clamp(2.65rem, 4.5vw, 4.25rem);
            font-weight: 500;
            line-height: 1.08;
            letter-spacing: -0.005em;
            color: #252923;
            margin: 0 0 1.25rem 0;
        }
        .hero-copy {
            font-size: 1.06rem;
            line-height: 1.68;
            color: #4A4F45;
            max-width: 470px;
            margin: 0 0 1.75rem 0;
        }
        .hero-meta-line {
            padding-top: 1.1rem;
            border-top: 1px solid #D8CDBB;
            font-size: 0.84rem;
            letter-spacing: 0.06em;
            color: #78816A;
            font-weight: 500;
        }
        .hero-photo-frame {
            background: #EEEAE0;
            border: 1px solid #D8CDBB;
            border-radius: 0.35rem;
            overflow: hidden;
            aspect-ratio: 16 / 10;
            box-shadow: 0 24px 48px rgba(37, 41, 35, 0.08);
        }
        .hero-photo-frame img {
            width: 100%;
            height: 100%;
            object-fit: cover;
            display: block;
        }
        .hero-fallback {
            width: 100%;
            height: 100%;
            background: linear-gradient(145deg, #EEEAE0 0%, #E5DFD2 100%);
            display: flex;
            flex-direction: column;
            align-items: center;
            justify-content: center;
            padding: 2rem;
            text-align: center;
            color: #78816A;
        }
        .hero-fallback-title {
            font-family: 'Cormorant Garamond', Georgia, serif;
            font-size: 1.6rem;
            color: #252923;
            margin-top: 0.75rem;
        }

        /* Editorial Section Intro */
        .section-kicker {
            font-size: 0.74rem;
            font-weight: 600;
            letter-spacing: 0.18em;
            text-transform: uppercase;
            color: #78816A;
            margin-bottom: 0.45rem;
        }
        .section-heading-main {
            font-family: 'Cormorant Garamond', Georgia, 'Times New Roman', serif;
            font-size: 2rem;
            font-weight: 500;
            color: #252923;
            letter-spacing: -0.01em;
            margin: 0 0 1.35rem 0;
        }

        /* Editorial Property Type Selector */
        .choice-panel {
            background: #F7F5EF;
            border: 1px solid #D8CDBB;
            border-bottom: none;
            border-radius: 0.35rem 0.35rem 0 0;
            padding: 1.35rem 1.5rem 1.05rem 1.5rem;
            transition: background-color 0.2s ease, border-color 0.2s ease;
        }
        .choice-panel-active {
            background: #EEEAE0;
            border-color: #78816A;
            border-top: 3px solid #78816A;
            padding-top: calc(1.35rem - 2px);
        }
        .choice-top {
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 0.75rem;
            margin-bottom: 0.45rem;
        }
        .choice-title {
            font-family: 'Cormorant Garamond', Georgia, 'Times New Roman', serif;
            font-size: 1.45rem;
            font-weight: 600;
            color: #252923;
            line-height: 1.2;
        }
        .choice-state {
            font-size: 0.7rem;
            font-weight: 600;
            letter-spacing: 0.14em;
            text-transform: uppercase;
            color: #A6AD96;
        }
        .choice-state-active {
            color: #78816A;
        }
        .choice-desc {
            font-size: 0.94rem;
            line-height: 1.5;
            color: #555B4F;
            margin: 0;
        }
        div[data-testid="stVerticalBlock"]:has(.choice-panel) div.stButton {
            margin-top: -1rem;
            margin-bottom: 1.75rem;
        }
        div[data-testid="stVerticalBlock"]:has(.choice-panel) div.stButton > button {
            border-radius: 0 0 0.35rem 0.35rem !important;
            min-height: 44px !important;
            font-size: 0.78rem !important;
            letter-spacing: 0.14em !important;
            text-transform: uppercase !important;
            font-weight: 600 !important;
        }

        /* Form Canvas */
        div[data-testid="stForm"] {
            background: #EEEAE0;
            border: 1px solid #D8CDBB;
            border-radius: 0.35rem;
            padding: 2.1rem 2.25rem 2.25rem 2.25rem;
        }
        @media (max-width: 768px) {
            div[data-testid="stForm"] {
                padding: 1.35rem 1.15rem 1.5rem 1.15rem;
            }
        }
        .form-col-title {
            font-family: 'Cormorant Garamond', Georgia, 'Times New Roman', serif;
            font-size: 1.45rem;
            font-weight: 600;
            color: #252923;
            padding-bottom: 0.65rem;
            margin-bottom: 1.15rem;
            border-bottom: 1px solid #D8CDBB;
        }

        /* Refined Input Fields */
        label[data-testid="stWidgetLabel"] p {
            font-size: 0.86rem !important;
            font-weight: 600 !important;
            letter-spacing: 0.02em !important;
            color: #252923 !important;
        }
        div[data-baseweb="select"] > div,
        div[data-baseweb="input"] > div {
            background-color: #FAF8F3 !important;
            border: 1px solid #D8CDBB !important;
            border-radius: 0.3rem !important;
            min-height: 44px !important;
            color: #252923 !important;
            transition: border-color 0.2s ease, box-shadow 0.2s ease !important;
        }
        div[data-baseweb="select"] > div:focus-within,
        div[data-baseweb="input"] > div:focus-within {
            border-color: #78816A !important;
            box-shadow: 0 0 0 1px #78816A !important;
        }
        div[data-baseweb="input"] input,
        div[data-baseweb="select"] span {
            color: #252923 !important;
            font-size: 0.96rem !important;
        }

        /* Olive Primary CTA & Restrained Secondary Buttons */
        button[data-testid="stBaseButton-primary"],
        button[kind="primary"] {
            background-color: #78816A !important;
            color: #F7F5EF !important;
            border: 1px solid #78816A !important;
            border-radius: 0.3rem !important;
            min-height: 52px !important;
            font-size: 0.84rem !important;
            font-weight: 600 !important;
            letter-spacing: 0.16em !important;
            text-transform: uppercase !important;
            transition: background-color 0.2s ease, border-color 0.2s ease, transform 0.15s ease !important;
        }
        button[data-testid="stBaseButton-primary"]:hover,
        button[kind="primary"]:hover {
            background-color: #636B56 !important;
            border-color: #636B56 !important;
            color: #FFFFFF !important;
        }
        button[data-testid="stBaseButton-secondary"],
        button[kind="secondary"] {
            background-color: #F7F5EF !important;
            color: #252923 !important;
            border: 1px solid #D8CDBB !important;
            border-radius: 0.3rem !important;
            transition: background-color 0.2s ease, border-color 0.2s ease !important;
        }
        button[data-testid="stBaseButton-secondary"]:hover,
        button[kind="secondary"]:hover {
            background-color: #EEEAE0 !important;
            border-color: #78816A !important;
            color: #252923 !important;
        }

        /* Expander Styling */
        div[data-testid="stExpander"] {
            background: #F7F5EF;
            border: 1px solid #D8CDBB !important;
            border-radius: 0.3rem !important;
        }
        div[data-testid="stExpander"] summary p {
            font-size: 0.8rem !important;
            font-weight: 600 !important;
            letter-spacing: 0.14em !important;
            text-transform: uppercase !important;
            color: #252923 !important;
        }

        /* Editorial Valuation Dossier Result */
        .dossier-wrap {
            background: #EEEAE0;
            border: 1px solid #D8CDBB;
            border-top: 3px solid #78816A;
            border-radius: 0.35rem;
            padding: 2.5rem 2.75rem;
            margin-top: 2.25rem;
            margin-bottom: 1.5rem;
        }
        @media (max-width: 768px) {
            .dossier-wrap {
                padding: 1.65rem 1.25rem;
            }
        }
        .dossier-eyebrow {
            font-size: 0.74rem;
            font-weight: 600;
            letter-spacing: 0.2em;
            text-transform: uppercase;
            color: #78816A;
            margin-bottom: 0.65rem;
        }
        .dossier-headline-row {
            display: flex;
            flex-wrap: wrap;
            align-items: baseline;
            justify-content: space-between;
            gap: 1.25rem;
        }
        .dossier-price {
            font-family: 'Cormorant Garamond', Georgia, 'Times New Roman', serif;
            font-size: clamp(2.85rem, 5.8vw, 4.5rem);
            font-weight: 600;
            line-height: 1;
            letter-spacing: -0.02em;
            color: #252923;
        }
        .dossier-ppsf {
            font-size: 1rem;
            color: #4A4F45;
            letter-spacing: 0.02em;
        }
        .dossier-ppsf strong {
            font-family: 'Cormorant Garamond', Georgia, serif;
            font-size: 1.55rem;
            font-weight: 600;
            color: #252923;
            margin-left: 0.35rem;
        }
        .dossier-rule {
            height: 1px;
            background: #D8CDBB;
            margin: 1.6rem 0 1.4rem 0;
        }
        .dossier-details-grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(175px, 1fr));
            gap: 1.25rem 2rem;
        }
        .dossier-detail-label {
            font-size: 0.72rem;
            font-weight: 600;
            letter-spacing: 0.14em;
            text-transform: uppercase;
            color: #78816A;
            margin-bottom: 0.3rem;
        }
        .dossier-detail-value {
            font-size: 1.02rem;
            font-weight: 500;
            color: #252923;
        }
        .dossier-imputed {
            margin-top: 1.4rem;
            padding-top: 1rem;
            border-top: 1px solid #D8CDBB;
            font-size: 0.9rem;
            color: #555B4F;
        }

        /* Editorial Footer */
        .editorial-footer {
            margin-top: 3rem;
            padding-top: 1.75rem;
            border-top: 1px solid #D8CDBB;
            display: flex;
            flex-wrap: wrap;
            align-items: baseline;
            justify-content: space-between;
            gap: 0.75rem 2rem;
        }
        .footer-brand {
            font-family: 'Cormorant Garamond', Georgia, serif;
            font-size: 1.2rem;
            font-weight: 600;
            letter-spacing: 0.14em;
            color: #252923;
        }
        .footer-tagline {
            font-size: 0.85rem;
            color: #78816A;
            margin-left: 0.85rem;
            letter-spacing: 0.04em;
        }
        .footer-disclaimer {
            font-size: 0.84rem;
            color: #62685B;
            margin: 0.65rem 0 0 0;
            line-height: 1.5;
        }
        /* About-the-model metrics: Streamlit colours the metric label and value
           from its own theme, which leaves them nearly invisible on this cream
           panel when the viewer's browser reports a dark theme. Pin both to the
           page ink so the section reads the same in either theme. */
        [data-testid="stExpander"] [data-testid="stMetricLabel"],
        [data-testid="stExpander"] [data-testid="stMetricLabel"] p,
        [data-testid="stExpander"] [data-testid="stMetricValue"],
        [data-testid="stExpander"] [data-testid="stMetricValue"] > div,
        [data-testid="stExpander"] [data-testid="stMetricDelta"] {
            color: #252923 !important;
        }
        [data-testid="stExpander"] [data-testid="stMetricLabel"] p {
            color: #4A4F45 !important;
            font-weight: 600;
        }
        [data-testid="stExpander"] [data-testid="stCaptionContainer"],
        [data-testid="stExpander"] [data-testid="stCaptionContainer"] p {
            color: #4A4F45 !important;
        }
        /* About-the-model header: in a dark browser theme the strip renders dark
           while the label inherits the page ink, which hides the title. Keep the
           strip dark and the label and toggle light, scoped to the expander that
           holds the metrics so nothing else on the page changes. */
        [data-testid="stExpander"]:has([data-testid="stMetricValue"]) summary {
            background-color: #171614 !important;
            color: #F7F5EF !important;
        }
        [data-testid="stExpander"]:has([data-testid="stMetricValue"]) summary p,
        [data-testid="stExpander"]:has([data-testid="stMetricValue"]) summary span,
        [data-testid="stExpander"]:has([data-testid="stMetricValue"]) summary svg {
            color: #F7F5EF !important;
            fill: #F7F5EF !important;
        }
        /* Form widgets: a dark browser theme hands these controls their own dark
           palette, which clashes with the cream page. Keep them on the warm light
           palette in every theme, with readable labels, values and placeholders. */
        [data-testid="stForm"] [data-testid="stTextInputRootElement"],
        [data-testid="stForm"] [data-testid="stNumberInputContainer"],
        [data-testid="stForm"] [data-testid="stDateInputField"],
        [data-testid="stForm"] [data-testid="stSelectbox"] div[role="group"],
        [data-testid="stForm"] div[data-baseweb="input"],
        [data-testid="stForm"] div[data-baseweb="select"] > div {
            background-color: #FAF8F3 !important;
            border: 1px solid #D8CDBB !important;
            border-radius: 6px !important;
        }
        [data-testid="stForm"] [data-testid="stWidgetLabel"],
        [data-testid="stForm"] [data-testid="stWidgetLabel"] p {
            color: #4A4F45 !important;
            font-weight: 600;
        }
        [data-testid="stForm"] [data-testid="stTextInputRootElement"] input,
        [data-testid="stForm"] [data-testid="stNumberInputContainer"] input,
        [data-testid="stForm"] [data-testid="stDateInputField"] input,
        [data-testid="stForm"] [data-testid="stSelectbox"] input,
        [data-testid="stForm"] [data-testid="stSelectbox"] div[role="group"] span,
        [data-testid="stForm"] [data-testid="stSelectbox"] div[role="group"] div {
            color: #252923 !important;
            -webkit-text-fill-color: #252923 !important;
            background-color: transparent !important;
        }
        [data-testid="stForm"] input::placeholder {
            color: #8A8578 !important;
            -webkit-text-fill-color: #8A8578 !important;
            opacity: 1 !important;
        }
        [data-testid="stForm"] [data-testid="stSelectbox"] svg,
        [data-testid="stForm"] [data-testid="stNumberInputContainer"] svg,
        [data-testid="stForm"] [data-testid="stDateInputField"] svg {
            fill: #4A4F45 !important;
            color: #4A4F45 !important;
        }
        [data-testid="stForm"] [data-testid="stTextInputRootElement"]:focus-within,
        [data-testid="stForm"] [data-testid="stNumberInputContainer"]:focus-within,
        [data-testid="stForm"] [data-testid="stDateInputField"]:focus-within,
        [data-testid="stForm"] [data-testid="stSelectbox"] div[role="group"]:focus-within {
            border-color: #78816A !important;
            box-shadow: 0 0 0 1px #78816A !important;
        }
        [data-testid="stForm"] [data-testid="stNumberInputContainer"] button {
            background-color: #EEEAE0 !important;
            border-color: #D8CDBB !important;
        }
        [data-testid="stForm"] [data-testid="stNumberInputContainer"] button svg {
            fill: #252923 !important;
        }
        /* Dropdown menu opened by the select boxes */
        div[data-baseweb="popover"] div[role="listbox"],
        div[data-baseweb="popover"] ul {
            background-color: #FAF8F3 !important;
            border: 1px solid #D8CDBB !important;
        }
        div[data-baseweb="popover"] [role="option"],
        div[data-baseweb="popover"] li {
            background-color: #FAF8F3 !important;
            color: #252923 !important;
        }
        div[data-baseweb="popover"] [role="option"]:hover,
        div[data-baseweb="popover"] li:hover,
        div[data-baseweb="popover"] [aria-selected="true"] {
            background-color: #EEEAE0 !important;
            color: #252923 !important;
        }
        /* Typography: keep the editorial serif on the headings where Streamlit's
           own heading rules would otherwise win, and set body and form copy in a
           plainer, easier-to-read stack. Sizes, colours and spacing unchanged. */
        h1.hero-headline,
        h2.section-heading-main,
        .form-col-title,
        [data-testid="stMarkdownContainer"] h1,
        [data-testid="stMarkdownContainer"] h2,
        [data-testid="stMarkdownContainer"] h3 {
            font-family: 'Cormorant Garamond', Georgia, 'Times New Roman', serif !important;
            font-weight: 500 !important;
        }
        .form-col-title {
            letter-spacing: 0.01em !important;
            font-weight: 500 !important;
        }
        [data-testid="stMarkdownContainer"] p,
        [data-testid="stWidgetLabel"] p,
        [data-testid="stCaptionContainer"] p {
            font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto,
                'Helvetica Neue', Arial, sans-serif;
        }
        [data-testid="stWidgetLabel"] p {
            font-weight: 500 !important;
            letter-spacing: 0.01em;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _render_header() -> None:
    st.markdown(
        """
        <header class="editorial-nav">
            <div class="nav-brand-group">
                <span class="nav-brand">ESTATE / USA</span>
                <span class="nav-descriptor">PROPERTY INTELLIGENCE</span>
            </div>
            <nav class="nav-links" aria-label="Primary">
                <a href="#valuation">VALUATION</a>
                <a href="#about-model">ABOUT</a>
            </nav>
        </header>
        """,
        unsafe_allow_html=True,
    )


def _render_hero(hero_data_uri: str | None) -> None:
    if hero_data_uri:
        media_html = f'<img src="{hero_data_uri}" alt="Contemporary American luxury residence in warm daylight" />'
    else:
        media_html = """
        <div class="hero-fallback">
            <svg width="84" height="56" viewBox="0 0 84 56" fill="none" xmlns="http://www.w3.org/2000/svg" aria-hidden="true">
                <path d="M6 48H78" stroke="#78816A" stroke-width="1.5"/>
                <path d="M14 48V24L42 10L70 24V48" stroke="#252923" stroke-width="1.5"/>
                <path d="M34 48V32H50V48" stroke="#78816A" stroke-width="1.5"/>
            </svg>
            <div class="hero-fallback-title">ESTATE / USA Architectural Valuation</div>
        </div>
        """

    st.markdown(
        f"""
        <section class="hero-grid">
            <div>
                <div class="hero-eyebrow">REAL ESTATE VALUATION</div>
                <h1 class="hero-headline">Every Property Has a Value.</h1>
                <p class="hero-copy">
                    Discover an estimated property value with intelligent real estate analytics
                    across the United States.
                </p>
                <div class="hero-meta-line">Residential Properties · Vacant Land · United States</div>
            </div>
            <div class="hero-photo-frame">
                {media_html}
            </div>
        </section>
        """,
        unsafe_allow_html=True,
    )


def _render_property_type_selector(current_type: str) -> str:
    col_res, col_land = st.columns(2, gap="large")
    options = [
        (
            col_res,
            PROPERTY_TYPE_RESIDENTIAL,
            "Single-family homes, townhomes, and residential dwellings.",
            "select_residential",
        ),
        (
            col_land,
            PROPERTY_TYPE_LAND,
            "Undeveloped acreage, residential lots, and land parcels.",
            "select_vacant_land",
        ),
    ]

    for col, title, desc, key in options:
        is_active = current_type == title
        panel_cls = "choice-panel choice-panel-active" if is_active else "choice-panel"
        state_cls = "choice-state choice-state-active" if is_active else "choice-state"
        state_txt = "Selected" if is_active else "Select"
        btn_label = f"Active · {title}" if is_active else f"Choose {title}"
        btn_type = "primary" if is_active else "secondary"

        with col:
            st.markdown(
                f"""
                <div class="{panel_cls}">
                    <div class="choice-top">
                        <span class="choice-title">{html.escape(title)}</span>
                        <span class="{state_cls}">{state_txt}</span>
                    </div>
                    <p class="choice-desc">{html.escape(desc)}</p>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.button(
                btn_label,
                key=key,
                type=btn_type,
                use_container_width=True,
                on_click=_set_property_type,
                args=(title,),
            )

    return st.session_state.get("property_type", current_type)


def _validate_ui_inputs(
    property_type: str,
    state: str | None,
    acre_lot: float | None,
    zip_code_raw: str,
    brokered_by_raw: str,
) -> list[str]:
    errors: list[str] = []
    if not state:
        errors.append("Please select a State / Territory.")
    if property_type == PROPERTY_TYPE_LAND and (acre_lot is None or acre_lot <= 0):
        errors.append("Please enter a lot size greater than 0 acres for Vacant Land.")
    zip_clean = zip_code_raw.strip()
    if zip_clean and not _ZIP_INPUT_RE.match(zip_clean):
        errors.append("ZIP Code must be 5 digits (e.g., 78701) or ZIP+4 format (e.g., 78701-1234).")
    broker_clean = brokered_by_raw.strip()
    if broker_clean and not _BROKER_INPUT_RE.match(broker_clean):
        errors.append("Broker ID must be a positive whole number or left blank.")
    return errors


def _build_raw_dataframe(
    property_type: str,
    status: str,
    state: str,
    city: str,
    zip_code: str,
    bed: float | None,
    bath: float | None,
    house_size: float | None,
    acre_lot: float | None,
    prev_sold_date: datetime.date | None,
    brokered_by: str,
) -> pd.DataFrame:
    is_vacant_land = property_type == PROPERTY_TYPE_LAND
    record = {
        "brokered_by": int(brokered_by.strip()) if brokered_by.strip() else None,
        "status": status,
        "bed": None if is_vacant_land else bed,
        "bath": None if is_vacant_land else bath,
        "acre_lot": acre_lot,
        "city": city.strip() if city.strip() else None,
        "state": state,
        "zip_code": zip_code.strip() if zip_code.strip() else None,
        "house_size": None if is_vacant_land else house_size,
        "prev_sold_date": prev_sold_date.isoformat() if prev_sold_date is not None else None,
    }
    return pd.DataFrame([record], columns=RAW_INPUT_COLUMNS)


def _format_location(city: str, state: str, zip_code: str) -> str:
    city_clean = city.strip()
    zip_clean = zip_code.strip()
    base = f"{city_clean}, {state}" if city_clean else state
    return f"{base} {zip_clean}" if zip_clean else base


def _render_prediction_dossier(
    result: dict[str, Any],
    city: str,
    state: str,
    zip_code: str,
    status: str,
) -> None:
    diag = result["predictions"][0]
    pred_usd = diag["predicted_price_usd"]
    is_land = diag["is_land"]
    ppsf = diag["price_per_sqft_usd"]
    eff = diag["effective_values"]
    was_imputed = bool(diag["imputed_fields"]) or bool(diag["no_house_info"])

    type_display = PROPERTY_TYPE_LAND if is_land else PROPERTY_TYPE_RESIDENTIAL
    location_display = _format_location(city, state, zip_code)
    status_display = STATUS_LABELS.get(status, status)

    ppsf_html = ""
    if not is_land and ppsf is not None:
        ppsf_html = (
            '<div class="dossier-ppsf">'
            f"Price per Sq Ft <strong>${ppsf:,.0f}</strong>"
            "</div>"
        )

    detail_blocks = [
        ("Property Type", type_display),
        ("Location", location_display),
        ("Listing Status", status_display),
    ]
    if not is_land:
        detail_blocks.append(("Bedrooms & Bathrooms", f"{eff['bed']:.0f} bd · {eff['bath']:g} ba"))
        detail_blocks.append(("House Size", f"{eff['house_size']:,.0f} sq ft"))
    detail_blocks.append(("Lot Size", f"{eff['acre_lot']:.2f} acres"))

    grid_items_html = "".join(
        f'<div><div class="dossier-detail-label">{html.escape(lbl)}</div>'
        f'<div class="dossier-detail-value">{html.escape(val)}</div></div>'
        for lbl, val in detail_blocks
    )

    imputed_html = ""
    if was_imputed:
        imputed_html = (
            '<div class="dossier-imputed">'
            "Some missing property details were estimated automatically."
            "</div>"
        )

    st.markdown(
        f"""
        <section class="dossier-wrap">
            <div class="dossier-eyebrow">YOUR PROPERTY ESTIMATE</div>
            <div class="dossier-headline-row">
                <div class="dossier-price">${pred_usd:,.0f}</div>
                {ppsf_html}
            </div>
            <div class="dossier-rule"></div>
            <div class="dossier-details-grid">
                {grid_items_html}
            </div>
            {imputed_html}
        </section>
        """,
        unsafe_allow_html=True,
    )


def _render_about_and_footer() -> None:
    st.markdown('<div id="about-model"></div>', unsafe_allow_html=True)
    st.write("")
    with st.expander("ABOUT THE MODEL", expanded=False):
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Holdout R² (log price)", "0.8573")
        c2.metric("Holdout MAE", "$129,606")
        c3.metric("Holdout median abs. % error", "16.6%")
        c4.metric("Holdout log RMSE", "0.4296")
        st.caption(
            "Holdout results of the final trained model in the project repository, measured "
            "on 444,306 held-out listings. They are aggregate results and not a guarantee for "
            "an individual property."
        )
        st.caption(
            "The public demo runs with different inference artifacts from that final model, "
            "so these scores do not measure the estimates this page returns."
        )

    st.markdown(
        """
        <footer class="editorial-footer">
            <div>
                <span class="footer-brand">ESTATE / USA</span>
                <span class="footer-tagline">Intelligent Property Valuation</span>
                <p class="footer-disclaimer">
                    Estimates are generated using historical real estate listing data and are not
                    professional appraisals.
                </p>
            </div>
        </footer>
        """,
        unsafe_allow_html=True,
    )


def main() -> None:
    _inject_styles()
    _render_header()

    hero_uri = load_hero_image_data_uri()
    _render_hero(hero_uri)

    try:
        model, artifacts = get_inference_resources()
    except ArtifactNotFoundError as exc:
        st.error(f"Required model or artifact file is missing: {exc}")
        st.stop()
    except PredictorError as exc:
        st.error(f"Unable to load valuation resources: {exc}")
        st.stop()

    if "property_type" not in st.session_state:
        st.session_state["property_type"] = PROPERTY_TYPE_RESIDENTIAL

    st.markdown(
        """
        <div id="valuation"></div>
        <div class="section-kicker">PROPERTY VALUATION</div>
        <h2 class="section-heading-main">Configure Property Profile</h2>
        """,
        unsafe_allow_html=True,
    )

    property_type = _render_property_type_selector(st.session_state["property_type"])

    constants = artifacts["constants"]
    state_options: list[str] = list(constants["known_states"])
    status_options: list[str] = list(constants["status_values"])

    with st.form("property_valuation_form", clear_on_submit=False):
        col_loc, col_details = st.columns(2, gap="large")

        with col_loc:
            st.markdown('<div class="form-col-title">Property Location</div>', unsafe_allow_html=True)
            state = st.selectbox(
                "State / Territory",
                options=state_options,
                index=None,
                placeholder="Select a state...",
            )
            city = st.text_input(
                "City",
                value="",
                placeholder="e.g., Austin (optional)",
            )
            zip_code = st.text_input(
                "ZIP Code",
                value="",
                placeholder="e.g., 78701 or 78701-1234 (optional)",
            )
            status = st.selectbox(
                "Listing Status",
                options=status_options,
                format_func=lambda s: STATUS_LABELS.get(s, s),
            )

        with col_details:
            st.markdown('<div class="form-col-title">Property Details</div>', unsafe_allow_html=True)
            if property_type == PROPERTY_TYPE_RESIDENTIAL:
                c_bed, c_bath = st.columns(2)
                bed = c_bed.number_input(
                    "Bedrooms",
                    min_value=1,
                    max_value=20,
                    value=3,
                    step=1,
                )
                bath = c_bath.number_input(
                    "Bathrooms",
                    min_value=1.0,
                    max_value=20.0,
                    value=2.0,
                    step=0.5,
                )
                house_size = st.number_input(
                    "House Size (sq ft)",
                    min_value=300,
                    max_value=50000,
                    value=1800,
                    step=50,
                )
                acre_lot = st.number_input(
                    "Lot Size (acres), optional",
                    min_value=0.0,
                    max_value=100000.0,
                    value=None,
                    step=0.05,
                    format="%.2f",
                    placeholder="Optional",
                )
            else:
                bed = None
                bath = None
                house_size = None
                acre_lot = st.number_input(
                    "Lot Size (acres)",
                    min_value=0.01,
                    max_value=100000.0,
                    value=1.00,
                    step=0.10,
                    format="%.2f",
                )

        with st.expander("Advanced Options", expanded=False):
            adv_left, adv_right = st.columns(2, gap="medium")
            prev_sold_date = adv_left.date_input(
                "Previous Sold Date",
                value=None,
                min_value=datetime.date(1900, 1, 1),
                max_value=datetime.date(2026, 12, 31),
            )
            brokered_by = adv_right.text_input(
                "Broker ID",
                value="",
                placeholder="Optional numeric ID",
            )

        submitted = st.form_submit_button(
            "ESTIMATE PROPERTY VALUE",
            type="primary",
            use_container_width=True,
        )

    if submitted:
        ui_errors = _validate_ui_inputs(property_type, state, acre_lot, zip_code, brokered_by)
        if ui_errors:
            for msg in ui_errors:
                st.error(msg)
        else:
            assert state is not None
            raw_df = _build_raw_dataframe(
                property_type=property_type,
                status=status,
                state=state,
                city=city,
                zip_code=zip_code,
                bed=float(bed) if bed is not None else None,
                bath=float(bath) if bath is not None else None,
                house_size=float(house_size) if house_size is not None else None,
                acre_lot=float(acre_lot) if acre_lot is not None else None,
                prev_sold_date=prev_sold_date,
                brokered_by=brokered_by,
            )

            try:
                result = predict_price(raw_df, model=model, artifacts=artifacts)
            except InputValidationError as exc:
                st.error(f"Invalid property input: {exc}")
            except PredictorError as exc:
                st.error(f"Prediction failed: {exc}")
            else:
                _render_prediction_dossier(result, city=city, state=state, zip_code=zip_code, status=status)

    _render_about_and_footer()


if __name__ == "__main__":
    main()
