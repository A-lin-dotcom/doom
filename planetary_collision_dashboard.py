from __future__ import annotations

import html
from io import BytesIO
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st
from sklearn.impute import SimpleImputer
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline


TARGET = "collision_outcome"
CSV_NAME = "planetary_collision_practice_dataset.csv"
REQUIRED_FEATURES = [
    "target_mass_earth",
    "projectile_to_target_mass_ratio",
    "approach_speed_over_mutual_escape_speed",
    "impact_speed_over_mutual_escape_speed",
    "impact_parameter",
    "target_spin_fraction_critical",
]
TEST_SIZE = 0.2

st.set_page_config(page_title="Collision Atlas", page_icon="🪐", layout="wide")
st.markdown(
    """
    <style>
    :root {
        color-scheme: dark;
        --ink: #eaf2ff;
        --muted: #9aabc2;
        --line: rgba(165, 190, 225, .14);
        --panel: rgba(16, 29, 48, .82);
        --cyan: #66e4da;
        --violet: #9c8cff;
    }
    .stApp {
        background:
            radial-gradient(ellipse at 86% 0%, rgba(80, 68, 160, .22), transparent 34%),
            radial-gradient(ellipse at 0% 40%, rgba(18, 123, 142, .12), transparent 36%),
            #07101d;
        color: var(--ink);
    }
    [data-testid="stHeader"] { background: rgba(7, 16, 29, .72); }
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0d1a2b 0%, #091321 100%);
        border-right: 1px solid var(--line);
    }
    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p { color: var(--muted); }
    .block-container { max-width: 1440px; padding-top: 2rem; padding-bottom: 4rem; }
    h1, h2, h3 { letter-spacing: -.035em; color: var(--ink); }
    [data-testid="stMetric"] {
        background: linear-gradient(145deg, rgba(22, 39, 62, .94), rgba(13, 25, 42, .94));
        border: 1px solid var(--line);
        border-radius: 18px;
        padding: 18px 20px;
        transition: transform .18s ease, border-color .18s ease;
    }
    [data-testid="stMetric"]:hover {
        transform: translateY(-2px);
        border-color: rgba(102, 228, 218, .42);
    }
    [data-testid="stMetricLabel"] { color: var(--muted); }
    [data-testid="stMetricValue"] { color: var(--ink); }
    [data-baseweb="tab-list"] {
        gap: 8px;
        background: rgba(12, 24, 40, .78);
        border: 1px solid var(--line);
        border-radius: 14px;
        padding: 6px;
    }
    [data-baseweb="tab"] { border-radius: 10px; height: 44px; }
    [aria-selected="true"][data-baseweb="tab"] {
        background: rgba(102, 228, 218, .12);
        color: var(--cyan);
    }
    div.stButton > button, div.stFormSubmitButton > button {
        border: 1px solid rgba(102, 228, 218, .48);
        border-radius: 12px;
        background: linear-gradient(110deg, #68e1d7, #a5f2d5);
        color: #07101d;
        font-weight: 700;
        transition: transform .18s ease, filter .18s ease;
    }
    div.stButton > button:hover, div.stFormSubmitButton > button:hover {
        transform: translateY(-1px);
        filter: brightness(1.06);
    }
    [data-testid="stDataFrame"], [data-testid="stPlotlyChart"], [data-testid="stVegaLiteChart"] {
        border: 1px solid var(--line);
        border-radius: 16px;
        overflow: hidden;
    }
    .atlas-brand {
        color: var(--ink);
        font-size: 1.05rem;
        font-weight: 750;
        letter-spacing: .04em;
        padding: .5rem 0 1.1rem;
    }
    .atlas-brand span { color: var(--cyan); }
    .hero {
        position: relative;
        isolation: isolate;
        overflow: hidden;
        padding: clamp(1.6rem, 4vw, 3.2rem);
        margin: .2rem 0 1.7rem;
        border: 1px solid rgba(177, 201, 239, .2);
        border-radius: 28px;
        background:
            radial-gradient(circle at 84% 47%, rgba(124, 101, 255, .28), transparent 24%),
            radial-gradient(circle at 90% 50%, rgba(80, 226, 218, .12), transparent 35%),
            linear-gradient(115deg, rgba(19, 38, 59, .98), rgba(12, 22, 40, .95));
        box-shadow: 0 24px 80px rgba(0, 0, 0, .22);
        animation: rise-in .55s ease-out both;
    }
    .hero::after {
        content: "";
        position: absolute;
        z-index: -1;
        width: 250px;
        height: 250px;
        top: 50%;
        right: 7%;
        border: 1px solid rgba(102, 228, 218, .22);
        border-radius: 50%;
        box-shadow: 0 0 0 25px rgba(102, 228, 218, .035), 0 0 0 55px rgba(156, 140, 255, .035);
        transform: translateY(-50%);
        pointer-events: none;
    }
    .hero-kicker {
        color: var(--cyan);
        font-size: .73rem;
        font-weight: 750;
        letter-spacing: .18em;
        text-transform: uppercase;
    }
    .hero h1 {
        max-width: 720px;
        margin: .8rem 0 .7rem;
        font-size: clamp(2.4rem, 6vw, 4.7rem);
        line-height: .99;
        letter-spacing: -.065em;
    }
    .hero h1 span {
        background: linear-gradient(100deg, #7be8dc 10%, #a99bff 75%);
        -webkit-background-clip: text;
        background-clip: text;
        color: transparent;
    }
    .hero-copy { max-width: 620px; color: #b6c4d9; font-size: 1.04rem; line-height: 1.65; }
    .hero-chip {
        display: inline-flex;
        margin-top: .9rem;
        padding: .42rem .72rem;
        border: 1px solid rgba(102, 228, 218, .25);
        border-radius: 999px;
        background: rgba(102, 228, 218, .08);
        color: #bff8ed;
        font-size: .76rem;
        font-weight: 650;
    }
    .section-eyebrow {
        margin: .2rem 0 .55rem;
        color: var(--cyan);
        font-size: .72rem;
        font-weight: 750;
        letter-spacing: .16em;
        text-transform: uppercase;
    }
    .helper-copy { color: var(--muted); font-size: .92rem; }
    @keyframes rise-in {
        from { opacity: 0; transform: translateY(9px); }
        to { opacity: 1; transform: translateY(0); }
    }
    @media (prefers-reduced-motion: reduce) {
        *, *::before, *::after { animation-duration: .01ms !important; transition-duration: .01ms !important; }
    }
    @media (max-width: 760px) {
        .hero::after { right: -100px; opacity: .45; }
        .block-container { padding-top: 1rem; }
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data(show_spinner=False)
def read_csv(contents: bytes) -> pd.DataFrame:
    return pd.read_csv(BytesIO(contents))


@st.cache_resource(show_spinner=False)
def fit_collision_model(
    frame: pd.DataFrame,
) -> tuple[Pipeline, pd.DataFrame, pd.Series, np.ndarray]:
    model_data = frame.dropna(subset=[TARGET]).copy()
    if len(model_data) < 4 or model_data[TARGET].nunique() < 2:
        raise ValueError("At least four labeled rows and two outcome classes are needed.")

    X_raw = model_data[REQUIRED_FEATURES]
    y = model_data[TARGET]
    model = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("classifier", DecisionTreeClassifier(max_depth=5, random_state=42)),
        ]
    )

    X_train, X_test, y_train, y_test = train_test_split(
        X_raw,
        y,
        test_size=TEST_SIZE,
        random_state=42,
    )
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    return model, X_raw, y_test, predictions


st.sidebar.markdown('<div class="atlas-brand">ORBITAL <span>/</span> ATLAS</div>', unsafe_allow_html=True)
st.sidebar.caption("COLLISION RESEARCH · INTERACTIVE LAB")
uploaded = st.sidebar.file_uploader("Load collision dataset", type=["csv"])
default_path = Path(__file__).with_name(CSV_NAME)
if uploaded is not None:
    try:
        df = read_csv(uploaded.getvalue())
    except (pd.errors.EmptyDataError, pd.errors.ParserError, UnicodeDecodeError) as exc:
        st.error(f"Could not read the uploaded CSV: {exc}")
        st.stop()
    data_source = uploaded.name
elif default_path.is_file():
    try:
        df = read_csv(default_path.read_bytes())
    except (pd.errors.EmptyDataError, pd.errors.ParserError, UnicodeDecodeError) as exc:
        st.error(f"Could not read {default_path.name}: {exc}")
        st.stop()
    data_source = default_path.name
else:
    st.sidebar.info(f"Upload `{CSV_NAME}` to explore the dataset.")
    st.markdown(
        """
        <section class="hero">
          <div class="hero-kicker">PLANETARY SCIENCE · MODEL LAB</div>
          <h1>Every impact<br>leaves a <span>signature.</span></h1>
          <p class="hero-copy">Explore collision simulations, trace the forces behind each outcome,
          and test a prediction model against your own planetary scenario.</p>
          <span class="hero-chip">↑ Upload a collision CSV in the sidebar to begin</span>
        </section>
        """,
        unsafe_allow_html=True,
    )
    st.stop()

if df.empty:
    st.error("The CSV contains no data rows.")
    st.stop()

missing_columns = sorted(set(REQUIRED_FEATURES + [TARGET]) - set(df.columns))
if missing_columns:
    st.error("This app expects the notebook's collision dataset schema.")
    st.write("Missing required columns:", missing_columns)
    st.stop()

st.markdown(
    f"""
    <section class="hero">
      <div class="hero-kicker">PLANETARY SCIENCE · MODEL LAB</div>
      <h1>Every impact<br>leaves a <span>signature.</span></h1>
      <p class="hero-copy">Explore collision simulations, trace the forces behind each outcome,
      and test a prediction model against your own planetary scenario.</p>
      <span class="hero-chip">● DATA READY &nbsp;·&nbsp; {html.escape(str(data_source))}</span>
    </section>
    """,
    unsafe_allow_html=True,
)
metric_cols = st.columns(4)
metric_cols[0].metric("Simulations", f"{len(df):,}")
metric_cols[1].metric("Features", f"{len(df.columns) - 1}")
metric_cols[2].metric("Outcome classes", str(df[TARGET].nunique(dropna=True)))
completeness = 100 * (1 - df.isna().sum().sum() / df.size)
metric_cols[3].metric("Data completeness", f"{completeness:.1f}%")

overview_tab, charts_tab, model_tab = st.tabs(
    ["◈  Overview", "✦  Explore charts", "⟡  Prediction studio"]
)
with overview_tab:
    st.markdown('<p class="section-eyebrow">01 / Dataset</p>', unsafe_allow_html=True)
    st.subheader("A closer look")
    st.markdown(
        '<p class="helper-copy">Inspect the simulation data and spot quality issues before modeling.</p>',
        unsafe_allow_html=True,
    )
    preview_rows = st.slider("Rows to preview", min_value=5, max_value=50, value=10, step=5)
    st.dataframe(df.head(preview_rows), width="stretch", height=360)
    missing = df.isna().sum().rename("Missing values").to_frame()
    missing["Missing (%)"] = (missing["Missing values"] / len(df) * 100).round(1)
    quality_left, quality_right = st.columns([1.2, 0.8], gap="large")
    with quality_left:
        st.subheader("Data quality")
        st.dataframe(missing, width="stretch", height=300)
    with quality_right:
        st.subheader("Outcome mix")
        st.bar_chart(df[TARGET].value_counts(), height=300)
        st.caption(f"{int(df.duplicated().sum()):,} duplicate rows detected.")

with charts_tab:
    st.markdown('<p class="section-eyebrow">02 / Explore</p>', unsafe_allow_html=True)
    st.subheader("Find the patterns")
    st.markdown(
        '<p class="helper-copy">Filter outcomes, change the axes, and hover over points to inspect each simulation.</p>',
        unsafe_allow_html=True,
    )
    numeric = df.select_dtypes(include=np.number)
    if numeric.shape[1] >= 2:
        controls = st.columns([1, 1, 1.5], gap="medium")
        x_default = (
            numeric.columns.get_loc("approach_speed_over_mutual_escape_speed")
            if "approach_speed_over_mutual_escape_speed" in numeric.columns
            else 0
        )
        y_default = (
            numeric.columns.get_loc("impact_speed_over_mutual_escape_speed")
            if "impact_speed_over_mutual_escape_speed" in numeric.columns
            else min(1, len(numeric.columns) - 1)
        )
        x_name = controls[0].selectbox("Horizontal axis", numeric.columns.tolist(), index=x_default)
        y_name = controls[1].selectbox("Vertical axis", numeric.columns.tolist(), index=y_default)
        outcome_options = df[TARGET].dropna().astype(str).unique().tolist()
        selected_outcomes = controls[2].multiselect(
            "Show outcomes",
            outcome_options,
            default=outcome_options,
        )
        scatter_data = df.loc[
            df[TARGET].astype(str).isin(selected_outcomes),
            [x_name, y_name, TARGET],
        ].dropna()
        if scatter_data.empty:
            st.info("Select at least one outcome with complete numeric values.")
        else:
            shown_rows = st.slider(
                "Points to render",
                min_value=1,
                max_value=len(scatter_data),
                value=min(2500, len(scatter_data)),
                step=max(1, min(250, len(scatter_data) // 20)),
                help="Limit the plotted sample for smoother interaction on large datasets.",
            )
            points = (
                scatter_data.sample(n=shown_rows, random_state=42)
                if shown_rows < len(scatter_data)
                else scatter_data
            )
            st.scatter_chart(
                points,
                x=x_name,
                y=y_name,
                color=TARGET,
                height=440,
                width="stretch",
            )
            st.caption(
                f"Showing {len(points):,} of {len(scatter_data):,} matching simulations · "
                "Hover for values and use the chart toolbar to zoom or select."
            )
    else:
        st.info("At least two numeric columns are needed for the scatter plot.")

    distribution_col, histogram_col = st.columns(2, gap="large")
    with distribution_col:
        st.subheader("Outcome distribution")
        outcome_counts = df[TARGET].value_counts()
        st.bar_chart(outcome_counts, height=310, width="stretch")
    with histogram_col:
        st.subheader("Feature distribution")
        if numeric.shape[1]:
            selected_feature = st.selectbox("Feature", numeric.columns.tolist())
            bins = st.slider("Histogram bins", 8, 48, 24, 4)
            values = numeric[selected_feature].replace([np.inf, -np.inf], np.nan).dropna()
            if not values.empty:
                histogram = pd.cut(values, bins=bins).value_counts(sort=False)
                histogram.index = histogram.index.astype(str)
                st.bar_chart(histogram, height=310, width="stretch")
            else:
                st.info("This field has no finite values to chart.")

    with st.expander("Correlation explorer", expanded=False):
        correlation_columns = st.multiselect(
            "Choose numeric features",
            numeric.columns.tolist(),
            default=numeric.columns.tolist()[: min(8, len(numeric.columns))],
        )
        if len(correlation_columns) >= 2:
            figure, axis = plt.subplots(
                figsize=(max(7, len(correlation_columns) * 0.75), 5)
            )
            sns.heatmap(
                numeric[correlation_columns].corr(),
                cmap="mako",
                center=0,
                annot=len(correlation_columns) <= 8,
                fmt=".2f",
                ax=axis,
            )
            axis.set_title("How numeric features move together")
            st.pyplot(figure, clear_figure=True)
            plt.close(figure)
        else:
            st.caption("Select two or more features to build the heatmap.")

with model_tab:
    st.markdown('<p class="section-eyebrow">03 / Predict</p>', unsafe_allow_html=True)
    st.subheader("Prediction studio")
    st.markdown(
        '<p class="helper-copy">This studio uses the notebook\'s trained-model setup: '
        'a depth-5 Decision Tree evaluated with an 80/20 train/test split.</p>',
        unsafe_allow_html=True,
    )
    try:
        with st.spinner("Training the notebook Decision Tree..."):
            model, X_raw, y_test, predictions = fit_collision_model(df)
    except (ValueError, TypeError) as exc:
        st.error(f"Could not train the model on this dataset: {exc}")
        st.stop()

    train_rows = len(df.dropna(subset=[TARGET])) - len(y_test)
    accuracy = accuracy_score(y_test, predictions)
    score_cols = st.columns(3)
    score_cols[0].metric("Test accuracy", f"{accuracy:.1%}")
    score_cols[1].metric("Evaluation rows", f"{len(y_test):,}")
    score_cols[2].metric("Model", "Decision Tree · depth 5")
    st.caption(
        f"Trained on {train_rows:,} labeled rows · "
        f"{(1 - TEST_SIZE):.0%} train / {TEST_SIZE:.0%} test"
    )

    report = classification_report(
        y_test, predictions, output_dict=True, zero_division=0
    )
    report_col, confusion_col = st.columns([1, 1.15], gap="large")
    with report_col:
        st.subheader("Classification report")
        st.dataframe(pd.DataFrame(report).transpose().round(3), width="stretch")
    with confusion_col:
        st.subheader("Confusion matrix")
        labels = model.named_steps["classifier"].classes_
        matrix = confusion_matrix(y_test, predictions, labels=labels)
        figure, axis = plt.subplots(figsize=(7, 5))
        sns.heatmap(
            matrix,
            annot=True,
            fmt="d",
            cmap="mako",
            xticklabels=labels,
            yticklabels=labels,
            ax=axis,
        )
        axis.set_xlabel("Predicted outcome")
        axis.set_ylabel("Actual outcome")
        st.pyplot(figure, clear_figure=True)
        plt.close(figure)

    st.divider()
    st.subheader("Try a collision scenario")
    st.markdown(
        '<p class="helper-copy">Adjust the starting conditions and predict an outcome. '
        'Inputs default to the dataset medians or most common categories.</p>',
        unsafe_allow_html=True,
    )
    defaults: dict[str, Any] = {}
    for column in X_raw.columns:
        if pd.api.types.is_numeric_dtype(X_raw[column]):
            median = X_raw[column].median()
            defaults[column] = float(median) if pd.notna(median) else 0.0
        else:
            modes = X_raw[column].mode(dropna=True)
            defaults[column] = modes.iloc[0] if not modes.empty else ""

    input_values: dict[str, Any] = {}
    with st.form("collision_prediction"):
        input_columns = st.columns(2)
        for index, column in enumerate(X_raw.columns):
            with input_columns[index % 2]:
                if pd.api.types.is_numeric_dtype(X_raw[column]):
                    input_values[column] = st.number_input(
                        column,
                        value=defaults[column],
                        format="%.6g",
                        help=f"Typical value: {defaults[column]:.4g}",
                    )
                else:
                    choices = sorted(X_raw[column].dropna().astype(str).unique())
                    if choices and len(choices) <= 100:
                        input_values[column] = st.selectbox(column, choices)
                    else:
                        input_values[column] = st.text_input(
                            column, value=str(defaults[column])
                        )
        predict = st.form_submit_button("Predict collision outcome")

    if predict:
        raw_input = pd.DataFrame([input_values], columns=X_raw.columns)
        prediction = model.predict(raw_input)[0]
        st.success(f"Predicted outcome: **{html.escape(str(prediction))}**")
        if hasattr(model, "predict_proba"):
            probabilities = model.predict_proba(raw_input)[0]
            confidence = float(np.max(probabilities))
            st.metric("Top class score", f"{confidence:.1%}")
            st.caption("Model scores are estimates, not calibrated certainty.")
            st.bar_chart(
                pd.Series(
                    probabilities,
                    index=model.named_steps["classifier"].classes_,
                ),
                height=220,
                width="stretch",
            )
