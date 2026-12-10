# -*- coding: utf-8 -*-
"""Online Shoppers Purchasing Intention — Streamlit Classification App."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import streamlit as st

# -----------------------------------------------------------------------------
# Page Configuration & Styling
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="Online Shoppers Purchasing Intention",
    page_icon="🛒",
    layout="wide",
)

PRIMARY_COLOR = "#1B4965"
ACCENT_COLOR = "#2A9D8F"
MUTED_COLOR = "#8D99AE"

st.markdown(
    f"""
    <style>
        [data-testid="stMetric"] {{
            background-color: var(--secondary-background-color);
            border: 1px solid rgba(128, 138, 153, 0.25);
            border-top: 3px solid {ACCENT_COLOR};
            border-radius: 10px;
            padding: 12px 16px;
        }}
        .info-card {{
            background-color: var(--secondary-background-color);
            border-left: 4px solid {ACCENT_COLOR};
            border-top: 1px solid rgba(128, 138, 153, 0.25);
            border-right: 1px solid rgba(128, 138, 153, 0.25);
            border-bottom: 1px solid rgba(128, 138, 153, 0.25);
            border-radius: 8px;
            padding: 14px 18px;
            margin-bottom: 12px;
            color: var(--text-color);
        }}
    </style>
    """,
    unsafe_allow_html=True,
)

# -----------------------------------------------------------------------------
# Constants & Feature Metadata
# -----------------------------------------------------------------------------
DATA_PATH = Path(__file__).resolve().parent / "data" / "online_shoppers_intention.csv"
UCI_URL = "https://archive.ics.uci.edu/dataset/468/online+shoppers+purchasing+intention+dataset"

TARGET_COL = "Revenue"

NUMERIC_COLS = [
    "Administrative",
    "Administrative_Duration",
    "Informational",
    "Informational_Duration",
    "ProductRelated",
    "ProductRelated_Duration",
    "BounceRates",
    "ExitRates",
    "PageValues",
    "SpecialDay",
]

CATEGORICAL_TEXT_COLS = ["Month", "VisitorType", "Weekend"]
CATEGORICAL_CODE_COLS = ["OperatingSystems", "Browser", "Region", "TrafficType"]
CATEGORICAL_COLS = CATEGORICAL_TEXT_COLS + CATEGORICAL_CODE_COLS
FEATURE_COLS = NUMERIC_COLS + CATEGORICAL_COLS

FEATURE_METADATA = {
    "Administrative": ("Predictor", "Numeric", "Number of administrative/account pages visited"),
    "Administrative_Duration": ("Predictor", "Numeric", "Total time spent on administrative pages (seconds)"),
    "Informational": ("Predictor", "Numeric", "Number of informational pages visited"),
    "Informational_Duration": ("Predictor", "Numeric", "Total time spent on informational pages (seconds)"),
    "ProductRelated": ("Predictor", "Numeric", "Number of product-related pages visited"),
    "ProductRelated_Duration": ("Predictor", "Numeric", "Total time spent on product pages (seconds)"),
    "BounceRates": ("Predictor", "Numeric", "Average Google Analytics bounce rate of visited pages"),
    "ExitRates": ("Predictor", "Numeric", "Average Google Analytics exit rate of visited pages"),
    "PageValues": ("Predictor", "Numeric", "Average Google Analytics value of pages visited before conversion"),
    "SpecialDay": ("Predictor", "Numeric", "Closeness of the visit date to a special shopping day (0.0 to 1.0)"),
    "Month": ("Predictor", "Categorical (Text)", "Month of the session (10 months; Jan and Apr are absent)"),
    "OperatingSystems": ("Predictor", "Categorical (Int-coded Nominal)", "Visitor operating system ID (nominal label, not ordinal)"),
    "Browser": ("Predictor", "Categorical (Int-coded Nominal)", "Visitor web browser ID (nominal label, not ordinal)"),
    "Region": ("Predictor", "Categorical (Int-coded Nominal)", "Geographic region ID of the session (nominal label)"),
    "TrafficType": ("Predictor", "Categorical (Int-coded Nominal)", "Traffic source category ID, e.g., banner or direct (nominal)"),
    "VisitorType": ("Predictor", "Categorical (Text)", "Visitor category: Returning_Visitor, New_Visitor, or Other"),
    "Weekend": ("Predictor", "Categorical (Boolean)", "Whether the session took place on a weekend"),
    "Revenue": ("Target", "Categorical (Boolean)", "Whether the session ended in a purchase (True / False)"),
}


# -----------------------------------------------------------------------------
# Data Loading
# -----------------------------------------------------------------------------
@st.cache_data
def load_raw_data() -> pd.DataFrame:
    """Load the Online Shoppers Purchasing Intention CSV using a relative path."""
    return pd.read_csv(DATA_PATH)


def build_schema_table(df: pd.DataFrame) -> pd.DataFrame:
    """Build a readable overview table of columns, roles, raw dtypes, and descriptions."""
    rows = []
    for col in df.columns:
        role, semantic_type, description = FEATURE_METADATA[col]
        rows.append(
            {
                "Column": col,
                "Role": role,
                "Raw dtype": str(df[col].dtype),
                "Semantic Type": semantic_type,
                "Unique Values": int(df[col].nunique()),
                "Missing": int(df[col].isnull().sum()),
                "Description": description,
            }
        )
    return pd.DataFrame(rows)


# -----------------------------------------------------------------------------
# Sidebar
# -----------------------------------------------------------------------------
def render_sidebar(df: pd.DataFrame) -> None:
    """Render sidebar with project summary and dataset quick facts."""
    with st.sidebar:
        st.title("🛒 Project Navigation")
        st.caption("Programming for Data Science — Term Project")
        st.markdown("---")

        st.subheader("Dataset Snapshot")
        purchase_rate = df[TARGET_COL].mean() * 100
        st.write(f"**Rows (Sessions):** {df.shape[0]:,}")
        st.write(f"**Predictors:** {len(FEATURE_COLS)} (10 numeric, 7 categorical)")
        st.write(f"**Target:** `{TARGET_COL}` (True / False)")
        st.write(f"**Purchase Rate:** {purchase_rate:.2f}%")
        st.write(f"**Missing Values:** {int(df.isnull().sum().sum())}")

        st.markdown("---")
        st.subheader("Model Performance")
        st.info(
            "The classification model will be added in **Tab 5**. "
            "Test Accuracy and Error Rate will be displayed here so they remain visible while exploring and predicting."
        )


# -----------------------------------------------------------------------------
# Tab 1: Data Overview
# -----------------------------------------------------------------------------
def render_tab1_overview(df: pd.DataFrame) -> None:
    """Render Tab 1: Problem statement, dataset overview, schema, summary, and target distribution."""
    st.header("1. Data Overview")

    # Problem description & why it matters today
    st.markdown(
        f"""
        <div class="info-card">
            <strong>Dataset:</strong> Online Shoppers Purchasing Intention Dataset (UCI ML Repository, ID: 468) —
            <a href="{UCI_URL}" target="_blank">Official UCI Source</a><br>
            <strong>Authors &amp; License:</strong> C. O. Sakar, S. O. Polat, M. Katircioglu, and Y. Kastro (2019) · CC BY 4.0<br><br>
            <strong>The Problem &amp; Why It Matters Today:</strong>
            In modern e-commerce, the vast majority of online store visits end without a purchase (around 85% in this dataset).
            Predicting whether an active browsing session will end in a transaction (<code>Revenue = True</code>) helps e-commerce
            businesses, digital marketing teams, and UX analysts reduce cart abandonment, trigger timely personalised offers,
            and allocate advertising budgets more effectively.<br><br>
            <strong>Unit of Observation:</strong> Each row represents a single, anonymised user browsing session from a real
            e-commerce website collected over a one-year period (each row belongs to a different user).
        </div>
        """,
        unsafe_allow_html=True,
    )

    # KPI summary row
    n_rows, n_cols = df.shape
    purchase_count = int(df[TARGET_COL].sum())
    purchase_pct = (purchase_count / n_rows) * 100
    missing_total = int(df.isnull().sum().sum())

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Total Sessions (Rows)", f"{n_rows:,}")
    m2.metric("Total Columns", f"{n_cols} ")
    m3.metric("Purchase Sessions (True)", f"{purchase_count:,} ({purchase_pct:.2f}%)")
    m4.metric("Missing Values", f"{missing_total}")

    # Data preview
    st.subheader("Data Preview")
    st.caption(f"Dataset shape: **{n_rows:,} rows × {n_cols} columns**. Showing the first 20 sessions below.")
    st.dataframe(df.head(20), width="stretch")

    # Target & predictive variables + data types
    st.subheader("Target, Predictive Variables & Data Types")
    schema_df = build_schema_table(df)
    st.dataframe(schema_df, width="stretch", hide_index=True)
    st.info(
        "**Important Data Type Note:** Although `OperatingSystems`, `Browser`, `Region`, and `TrafficType` are stored "
        "as integers (`int64`) in the raw CSV, they are **nominal category codes** rather than numerical quantities. "
        "Treating them as categorical variables prevents misleading correlations and distance calculations in later steps."
    )

    # Statistical summary (describe())
    st.subheader("Statistical Summary of Numeric Features (`describe()`)")
    st.caption(
        "Computed on the 10 true numeric predictors only (excluding the 4 integer-coded nominal IDs so means and standard deviations stay meaningful)."
    )
    numeric_summary = df[NUMERIC_COLS].describe().T
    numeric_summary["skewness"] = df[NUMERIC_COLS].skew()
    st.dataframe(numeric_summary.round(4), width="stretch")

    # Target class distribution
    st.subheader("Target Class Distribution (`Revenue`)")
    col_chart, col_info = st.columns([1.4, 1.0])

    counts = df[TARGET_COL].value_counts().reindex([False, True])
    percentages = (counts / n_rows) * 100
    labels = ["No Purchase (False)", "Purchase (True)"]

    with col_chart:
        fig, ax = plt.subplots(figsize=(6.5, 4.0))
        bars = ax.bar(labels, counts.values, color=[MUTED_COLOR, ACCENT_COLOR], width=0.55, edgecolor="#222222", linewidth=0.6)
        ax.set_title("Session Outcome Distribution (Revenue)", fontsize=12, fontweight="bold", pad=12)
        ax.set_ylabel("Number of Sessions")
        ax.set_ylim(0, counts.max() * 1.18)
        ax.grid(axis="y", linestyle="--", alpha=0.35)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

        for bar, cnt, pct in zip(bars, counts.values, percentages.values):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + counts.max() * 0.025,
                f"{cnt:,}\n({pct:.2f}%)",
                ha="center",
                va="bottom",
                fontsize=10,
                fontweight="bold",
            )

        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    with col_info:
        dist_df = pd.DataFrame(
            {
                "Class": labels,
                "Session Count": counts.values,
                "Percentage (%)": percentages.round(2).values,
            }
        )
        st.dataframe(dist_df, width="stretch", hide_index=True)
        st.markdown(
            f"""
            **Class Imbalance Observation:**
            - **{percentages[False]:.2f}%** of sessions end without a purchase (`Revenue = False`), while only **{percentages[True]:.2f}%** result in a purchase (`Revenue = True`).
            - This creates a **majority-class baseline accuracy of {percentages[False]:.2f}%** (predicting `False` for every session).
            - In Tab 5, we will use a **stratified** train/test split (`stratify=y`) so both sets preserve this exact class ratio, and evaluate whether our classifier meaningfully beats this baseline.
            """
        )


# -----------------------------------------------------------------------------
# Tab 2: Data Visualization
# -----------------------------------------------------------------------------
def render_tab2_visualization(df: pd.DataFrame) -> None:
    """Render Tab 2: Box plot, histogram, and scatter plot with interpretations."""
    st.header("2. Data Visualization")
    st.caption(
        "Exploring key numeric variables and how they differ between non-purchasing and purchasing sessions "
        "using the three chart types covered in class: box plot, histogram, and scatter plot."
    )

    plot_df = df[["ProductRelated", "ExitRates", "PageValues", TARGET_COL]].copy()
    plot_df["Outcome"] = plot_df[TARGET_COL].map(
        {False: "No Purchase (False)", True: "Purchase (True)"}
    )
    outcome_palette = {
        "No Purchase (False)": MUTED_COLOR,
        "Purchase (True)": ACCENT_COLOR,
    }

    # --- Chart 1: Box Plot (ProductRelated by Revenue) ---
    st.subheader("1. Box Plot — Product-Related Pages Visited by Session Outcome")
    col_chart1, col_text1 = st.columns([1.6, 1.0])

    with col_chart1:
        with sns.axes_style("whitegrid"):
            fig1, ax1 = plt.subplots(figsize=(7.5, 4.2))
            sns.boxplot(
                x="ProductRelated",
                y="Outcome",
                hue="Outcome",
                data=plot_df,
                palette=outcome_palette,
                legend=False,
                ax=ax1,
                flierprops=dict(marker="o", markersize=3, alpha=0.35),
            )
            ax1.set_title(
                "Product-Related Pages Visited: No Purchase vs. Purchase",
                fontsize=12,
                fontweight="bold",
                pad=10,
            )
            ax1.set_xlabel("Number of Product-Related Pages Visited")
            ax1.set_ylabel("Session Outcome (Revenue)")
            fig1.tight_layout()
            st.pyplot(fig1)
            plt.close(fig1)

    with col_text1:
        st.markdown(
            """
            <div class="info-card">
                <strong>Interpretation</strong><br><br>
                This box plot compares the number of product-related pages visited across non-purchasing and
                purchasing sessions. Sessions ending in a purchase have nearly double the median page views
                (<strong>29</strong> vs. <strong>16</strong>) and a noticeably higher upper quartile
                (<strong>Q3 = 57</strong> vs. <strong>35</strong>), while both groups exhibit right-side
                outliers reaching up to 705 pages. This upward shift shows that buyers actively browse and
                compare products across the catalog rather than leaving after a single item, indicating that
                <code>ProductRelated</code> is a useful supporting signal for our classifier despite partial
                overlap between the two boxes.
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("---")

    # --- Chart 2: Histogram (ExitRates Distribution) ---
    st.subheader("2. Histogram — Distribution of Session Exit Rates")
    col_chart2, col_text2 = st.columns([1.6, 1.0])

    with col_chart2:
        with sns.axes_style("whitegrid"):
            fig2, ax2 = plt.subplots(figsize=(7.5, 4.2))
            sns.histplot(
                data=plot_df,
                x="ExitRates",
                bins=25,
                kde=True,
                color=ACCENT_COLOR,
                edgecolor="white",
                ax=ax2,
            )
            mean_exit = float(plot_df["ExitRates"].mean())
            median_exit = float(plot_df["ExitRates"].median())
            ax2.axvline(
                mean_exit,
                color="#E76F51",
                linestyle="--",
                linewidth=2,
                label=f"Mean = {mean_exit:.4f}",
            )
            ax2.axvline(
                median_exit,
                color=PRIMARY_COLOR,
                linestyle=":",
                linewidth=2,
                label=f"Median = {median_exit:.4f}",
            )
            ax2.set_title(
                "Distribution of Average Session Exit Rates",
                fontsize=12,
                fontweight="bold",
                pad=10,
            )
            ax2.set_xlabel("Average Exit Rate of Visited Pages")
            ax2.set_ylabel("Number of Sessions")
            ax2.legend()
            fig2.tight_layout()
            st.pyplot(fig2)
            plt.close(fig2)

    with col_text2:
        st.markdown(
            """
            <div class="info-card">
                <strong>Interpretation</strong><br><br>
                This histogram displays the distribution of average session <code>ExitRates</code> across all
                12,330 browsing sessions. Because the mean (<strong>0.0431</strong>) is substantially higher
                than the median (<strong>0.0252</strong>), the distribution is clearly right-skewed, with a
                distinct secondary spike at <strong>0.20</strong> representing visitors who leave immediately
                from the landing page without further interaction. This separates users into active browsers
                and immediate-exit visitors—an important signal for classification, since high exit-rate
                sessions (<code>ExitRates ≥ 0.10</code>) convert at only <strong>0.55%</strong>, making
                <code>ExitRates</code> a strong negative indicator of purchase intention.
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("---")

    # --- Chart 3: Scatter Plot (ExitRates vs PageValues colored by Revenue) ---
    st.subheader("3. Scatter Plot — Exit Rates vs. Page Values by Session Outcome")
    col_chart3, col_text3 = st.columns([1.6, 1.0])

    with col_chart3:
        with sns.axes_style("whitegrid"):
            fig3, ax3 = plt.subplots(figsize=(7.5, 4.4))
            sns.scatterplot(
                x="ExitRates",
                y="PageValues",
                hue="Outcome",
                data=plot_df,
                palette=outcome_palette,
                alpha=0.55,
                s=24,
                edgecolor="none",
                ax=ax3,
            )
            ax3.set_title(
                "Exit Rates vs. Page Values Colored by Session Outcome",
                fontsize=12,
                fontweight="bold",
                pad=10,
            )
            ax3.set_xlabel("Average Exit Rate")
            ax3.set_ylabel("Average Page Values")
            ax3.legend(title="Session Outcome")
            fig3.tight_layout()
            st.pyplot(fig3)
            plt.close(fig3)

    with col_text3:
        st.markdown(
            """
            <div class="info-card">
                <strong>Interpretation</strong><br><br>
                This scatter plot examines the joint relationship between <code>ExitRates</code> and
                <code>PageValues</code>, colored by session outcome (<code>Revenue</code>). Purchasing
                sessions concentrate heavily in the low-exit, positive-value region
                (<code>ExitRates &lt; 0.05</code> and <code>PageValues &gt; 0</code>, covering
                <strong>80.6%</strong> of purchases), whereas non-purchasing sessions cluster overwhelmingly
                along the <code>PageValues = 0</code> axis (<strong>88.6%</strong> of non-purchases).
                Practically, shoppers who reach high-value pages such as cart or checkout views while staying
                engaged on the site are far more likely to buy, and this sharp visual separation shows that
                combining these two features gives our classification model strong discriminatory power.
            </div>
            """,
            unsafe_allow_html=True,
        )


# -----------------------------------------------------------------------------
# Main Application Entry Point
# -----------------------------------------------------------------------------
def main() -> None:
    df_raw = load_raw_data()
    render_sidebar(df_raw)

    st.title("🛒 Online Shoppers Purchasing Intention Classifier")
    st.caption(
        "End-to-end classification workflow exploring e-commerce browsing sessions to predict purchase intention (`Revenue`)."
    )

    tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs(
        [
            "1. Data Overview",
            "2. Data Visualization",
            "3. Data Pre-processing",
            "4. Feature Importance",
            "5. Classification Model",
            "6. Make a Prediction",
        ]
    )

    with tab1:
        render_tab1_overview(df_raw)

    with tab2:
        render_tab2_visualization(df_raw)

    with tab3:
        st.header("3. Data Pre-processing")
        st.info("Coming in Step 3: Missing-value verification, correlation heatmap, one-hot encoding, outlier analysis, and scale check.")

    with tab4:
        st.header("4. Feature Importance & Selection")
        st.info("Coming in Step 4: Training-set-only Random Forest importance and correlation ranking with charts and interpretation.")

    with tab5:
        st.header("5. Classification Model")
        st.info("Coming in Step 5: Leakage-free Random Forest Pipeline with stratified train/test split and test-set metrics.")

    with tab6:
        st.header("6. Make a Prediction")
        st.info("Coming in Step 6: Interactive prediction form applying the exact training Pipeline to user inputs.")


if __name__ == "__main__":
    main()
