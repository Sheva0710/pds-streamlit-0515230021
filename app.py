# -*- coding: utf-8 -*-
"""Online Shoppers Purchasing Intention — Streamlit Classification App."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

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
        [data-testid="stMetricValue"] {{
            font-size: 1.65rem;
            white-space: normal;
            overflow-wrap: break-word;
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
def render_sidebar(df: pd.DataFrame, model_bundle: dict) -> None:
    """Render sidebar with project summary, dataset snapshot, and persistent test-set model metrics."""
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
        st.caption("Random Forest · Full 17 Features · 200 Trees")
        acc_pct = model_bundle["test_accuracy"] * 100
        err_pct = model_bundle["test_error_rate"] * 100
        base_pct = model_bundle["baseline_accuracy"] * 100
        gain_pp = acc_pct - base_pct

        st.metric("Test Accuracy", f"{acc_pct:.2f}%")
        st.metric("Test Error Rate (1 − Acc)", f"{err_pct:.2f}%")
        st.caption(
            f"Evaluated on **{len(model_bundle['y_test']):,}** held-out test sessions "
            f"(+{gain_pp:.2f} pp vs. {base_pct:.2f}% majority-class baseline; leakage-free)."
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
# Tab 3: Data Pre-processing
# -----------------------------------------------------------------------------
@st.cache_data
def compute_preprocessing_artifacts(df: pd.DataFrame) -> dict:
    """Compute exploratory Before/After pre-processing tables without mutating raw data."""
    n_rows = len(df)

    # 1. Missing values table
    missing_df = pd.DataFrame(
        {
            "Column": df.columns,
            "Missing Count": df.isnull().sum().values,
            "Missing (%)": (df.isnull().mean().values * 100).round(2),
        }
    )

    # 2. Exact duplicate summary
    dups = df[df.duplicated(keep="first")]
    n_dups = int(len(dups))
    dup_pct = (n_dups / n_rows) * 100

    # 3. Before/After dtype conversion for the 7 categorical predictors
    df_typed = df.copy()
    for col in CATEGORICAL_COLS:
        df_typed[col] = df_typed[col].astype("category")

    dtype_before_after = pd.DataFrame(
        [
            {
                "Column": col,
                "Category Group": (
                    "Integer-coded Nominal" if col in CATEGORICAL_CODE_COLS else "Text / Boolean"
                ),
                "Before dtype": str(df[col].dtype),
                "After dtype": str(df_typed[col].dtype),
                "Unique Categories": int(df[col].nunique()),
            }
            for col in CATEGORICAL_COLS
        ]
    )

    # 4. Correlation matrix (10 true numeric predictors only)
    corr_matrix = df[NUMERIC_COLS].corr()
    pair_rows = []
    for i in range(len(NUMERIC_COLS)):
        for j in range(i + 1, len(NUMERIC_COLS)):
            r_val = float(corr_matrix.iloc[i, j])
            if abs(r_val) >= 0.40:
                pair_rows.append(
                    {
                        "Feature 1": NUMERIC_COLS[i],
                        "Feature 2": NUMERIC_COLS[j],
                        "Pearson r": round(r_val, 4),
                    }
                )
    top_corr_df = pd.DataFrame(pair_rows).sort_values(
        by="Pearson r", key=lambda s: s.abs(), ascending=False
    )

    # 5. One-Hot Encoding exploratory Before / After (7 categorical features)
    ohe = OneHotEncoder(sparse_output=False, handle_unknown="ignore")
    encoded_cat = ohe.fit_transform(df_typed[CATEGORICAL_COLS].astype(str))
    encoded_cat_cols = list(ohe.get_feature_names_out(CATEGORICAL_COLS))

    ohe_summary_df = pd.DataFrame(
        [
            {
                "Column": col,
                "Categories (Before)": int(df_typed[col].nunique()),
                "Binary 0/1 Columns (After)": int(df_typed[col].nunique()),
            }
            for col in CATEGORICAL_COLS
        ]
    )

    sample_idx = [0, 1, 5, 198, 5457]
    ohe_before_sample = df_typed.loc[sample_idx, ["Month", "VisitorType", "Weekend", "Region"]].copy()
    ohe_before_sample.index.name = "Row"

    encoded_full_df = pd.DataFrame(encoded_cat, columns=encoded_cat_cols, dtype=int)
    preview_ohe_cols = [
        c for c in encoded_cat_cols if c.startswith(("VisitorType_", "Weekend_"))
    ] + ["Month_Feb", "Month_Mar", "Month_Oct", "Region_1", "Region_3", "Region_9"]
    ohe_after_sample = encoded_full_df.loc[sample_idx, preview_ohe_cols].copy()
    ohe_after_sample.index.name = "Row"

    # 6. IQR Outlier analysis (10 numeric predictors)
    total_purchases = int(df[TARGET_COL].sum())
    iqr_rows = []
    any_outlier_mask = pd.Series(False, index=df.index)
    for col in NUMERIC_COLS:
        s = df[col]
        q1 = float(s.quantile(0.25))
        q3 = float(s.quantile(0.75))
        iqr = q3 - q1
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        out_mask = (s < lower) | (s > upper)
        any_outlier_mask |= out_mask
        n_out = int(out_mask.sum())
        n_out_purchases = int((out_mask & df[TARGET_COL]).sum())
        iqr_rows.append(
            {
                "Feature": col,
                "Q1": round(q1, 4),
                "Q3": round(q3, 4),
                "IQR": round(iqr, 4),
                "Upper Fence": round(upper, 4),
                "Outliers": n_out,
                "Outlier (%)": round((n_out / n_rows) * 100, 2),
                "Purchases Flagged": n_out_purchases,
                "% of All Purchases": round((n_out_purchases / total_purchases) * 100, 2),
            }
        )
    iqr_df = pd.DataFrame(iqr_rows)
    any_outlier_count = int(any_outlier_mask.sum())
    any_outlier_pct = (any_outlier_count / n_rows) * 100
    purchases_lost_count = int((any_outlier_mask & df[TARGET_COL]).sum())
    purchases_lost_pct = (purchases_lost_count / total_purchases) * 100

    # 7. Scale check table (sorted by Range descending)
    scale_rows = []
    for col in NUMERIC_COLS:
        s = df[col]
        min_v = float(s.min())
        max_v = float(s.max())
        scale_rows.append(
            {
                "Feature": col,
                "Min": round(min_v, 4),
                "Median": round(float(s.median()), 4),
                "Mean": round(float(s.mean()), 4),
                "Max": round(max_v, 4),
                "Range (Max - Min)": round(max_v - min_v, 4),
                "Std": round(float(s.std()), 4),
            }
        )
    scale_df = pd.DataFrame(scale_rows).sort_values(
        by="Range (Max - Min)", ascending=False
    )

    return {
        "missing_df": missing_df,
        "missing_total": int(df.isnull().sum().sum()),
        "n_dups": n_dups,
        "dup_pct": dup_pct,
        "dtype_before_after": dtype_before_after,
        "corr_matrix": corr_matrix,
        "top_corr_df": top_corr_df,
        "n_ohe_cat_cols": len(encoded_cat_cols),
        "n_total_encoded": len(NUMERIC_COLS) + len(encoded_cat_cols),
        "ohe_summary_df": ohe_summary_df,
        "ohe_before_sample": ohe_before_sample,
        "ohe_after_sample": ohe_after_sample,
        "iqr_df": iqr_df,
        "any_outlier_count": any_outlier_count,
        "any_outlier_pct": any_outlier_pct,
        "purchases_lost_count": purchases_lost_count,
        "purchases_lost_pct": purchases_lost_pct,
        "total_purchases": total_purchases,
        "scale_df": scale_df,
    }


def render_tab3_preprocessing(df: pd.DataFrame) -> None:
    """Render Tab 3: Data health, correlation heatmap, one-hot encoding, IQR outliers, scale check, and leakage note."""
    st.header("3. Data Pre-processing")
    st.caption(
        "Applying the data pre-processing steps that this dataset genuinely requires, inspecting Before/After results, "
        "checking feature scales, and documenting our leakage-free modeling strategy."
    )

    prep = compute_preprocessing_artifacts(df)

    # -------------------------------------------------------------------------
    # Section 1: Data Health & Data Type Correction
    # -------------------------------------------------------------------------
    st.subheader("1. Data Health Verification & Data Type Correction (Before / After)")
    h1, h2, h3 = st.columns(3)
    h1.metric("Missing Values (All 18 Columns)", f"{prep['missing_total']}")
    h2.metric("Exact Duplicate Rows (Kept)", f"{prep['n_dups']} ({prep['dup_pct']:.2f}%)")
    h3.metric("Nominal IDs (int64 → category)", "4 columns")

    col_dtype, col_health_text = st.columns([1.45, 1.0])
    with col_dtype:
        st.markdown("**Before / After Data Types (7 Categorical Predictors)**")
        st.dataframe(prep["dtype_before_after"], width="stretch", hide_index=True)
        with st.expander("View Missing-Value Verification Table (All 18 Columns)"):
            st.dataframe(prep["missing_df"], width="stretch", hide_index=True)

    with col_health_text:
        st.markdown(
            """
            <div class="info-card">
                <strong>Data Health &amp; Type Decision</strong><br><br>
                Because all 18 columns contain <strong>0 missing values</strong>, no missing-value imputation was
                required. Duplicate inspection identified <strong>125 identical rows (1.01%)</strong>; however,
                every single one is a zero-duration, single-page bounce session (<code>Revenue = False</code>,
                <code>BounceRates = 0.20</code>, <code>ExitRates = 0.20</code>). Since each row in the UCI dataset
                represents a distinct user session, these records reflect genuine independent bounces and were
                intentionally retained. Finally, the four integer-coded nominal identifiers
                (<code>OperatingSystems</code>, <code>Browser</code>, <code>Region</code>, <code>TrafficType</code>)
                were explicitly cast to the <code>category</code> data type to prevent artificial numerical ordering
                or meaningless correlation values.
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("---")

    # -------------------------------------------------------------------------
    # Section 2: Technique 1 — Correlation Analysis & Heatmap
    # -------------------------------------------------------------------------
    st.subheader("2. Technique 1 — Correlation Analysis & Heatmap (10 True Numeric Predictors)")
    col_heat, col_heat_text = st.columns([1.55, 1.0])

    with col_heat:
        fig_corr, ax_corr = plt.subplots(figsize=(8.8, 7.0))
        sns.heatmap(
            prep["corr_matrix"],
            annot=True,
            fmt=".2f",
            cmap="RdBu_r",
            center=0,
            vmin=-1,
            vmax=1,
            square=True,
            linewidths=0.5,
            cbar_kws={"shrink": 0.8, "label": "Pearson Correlation (r)"},
            ax=ax_corr,
        )
        ax_corr.set_title(
            "Pearson Correlation Matrix (10 Numeric Predictors)",
            fontsize=12,
            fontweight="bold",
            pad=12,
        )
        ax_corr.tick_params(axis="x", rotation=40)
        plt.setp(ax_corr.get_xticklabels(), ha="right")
        fig_corr.tight_layout()
        st.pyplot(fig_corr)
        plt.close(fig_corr)

    with col_heat_text:
        st.markdown("**Strongly Correlated Pairs (`|r| ≥ 0.40`)**")
        st.dataframe(prep["top_corr_df"], width="stretch", hide_index=True)
        st.markdown(
            """
            <div class="info-card">
                <strong>Interpretation</strong><br><br>
                The correlation heatmap was computed strictly on the 10 true numeric variables, excluding the
                integer-coded nominal IDs so no spurious relationships are introduced. The strongest positive
                correlations occur between <code>BounceRates</code> and <code>ExitRates</code>
                (<strong>r = +0.9130</strong>) and between <code>ProductRelated</code> and
                <code>ProductRelated_Duration</code> (<strong>r = +0.8609</strong>), while the remaining
                page-count and duration pairs show moderate-to-strong positive relationships
                (<strong>r ≈ 0.60–0.62</strong>). This aligns closely with real browsing behavior: visitors who view
                more pages naturally spend more time on them, and sessions with high bounce rates also exhibit high
                exit rates. Although these pairs introduce partial redundancy (multicollinearity), tree-based models
                like Random Forest are far less sensitive to correlated predictors than linear models.
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("---")

    # -------------------------------------------------------------------------
    # Section 3: Technique 2 — Categorical Encoding (One-Hot Encoding)
    # -------------------------------------------------------------------------
    st.subheader("3. Technique 2 — Categorical Encoding (One-Hot Encoding: Before / After)")
    e1, e2, e3 = st.columns(3)
    e1.metric("Before Encoding (10 numerical + 7 categorical)", f"{len(FEATURE_COLS)} predictors")
    e2.metric("Categorical Expansion (7 cols)", f"{prep['n_ohe_cat_cols']} binary cols")
    e3.metric("After Encoding (Total)", f"{prep['n_total_encoded']} features")

    col_ohe_tbl, col_ohe_text = st.columns([1.2, 1.0])
    with col_ohe_tbl:
        st.markdown("**Category-to-Binary Expansion by Column**")
        st.dataframe(prep["ohe_summary_df"], width="stretch", hide_index=True)

    with col_ohe_text:
        st.markdown(
            """
            <div class="info-card">
                <strong>Why One-Hot Encoding?</strong><br><br>
                Because none of the 7 categorical predictors (<code>Month</code>, <code>VisitorType</code>,
                <code>Weekend</code>, and the 4 nominal IDs) follow a natural ordinal order, <strong>One-Hot
                Encoding</strong> was selected over Label Encoding to avoid imposing a false numerical ranking
                across categories. This transformation expands the 17 raw predictors into <strong>75 model-ready
                features</strong> (10 numeric + 65 binary 0/1 indicators). During modeling in Tab 5,
                <code>OneHotEncoder(handle_unknown="ignore")</code> will be fitted exclusively on the training set
                (<code>X_train</code>), ensuring that any unseen category in the test set or Tab 6 user input is
                handled safely as an all-zero vector without crashing the application.
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("**Before vs. After Sample Preview (5 Sessions — Selected Columns)**")
    col_before, col_after = st.columns([1.0, 1.85])
    with col_before:
        st.caption("Before: Raw categorical values")
        st.dataframe(prep["ohe_before_sample"], width="stretch")
    with col_after:
        st.caption("After: Binary 0/1 One-Hot indicators (excerpt)")
        st.dataframe(prep["ohe_after_sample"], width="stretch")

    st.markdown("---")

    # -------------------------------------------------------------------------
    # Section 4: Technique 3 (Supporting) — IQR Outlier Detection
    # -------------------------------------------------------------------------
    st.subheader("4. Supporting Analysis — Outlier Detection (IQR Method)")
    o1, o2, o3 = st.columns(3)
    o1.metric("PageValues Purchases Flagged", "80.61% (1,538)")
    o2.metric(
        "Rows Flagged (≥1 Feature)",
        f"{prep['any_outlier_pct']:.2f}% ({prep['any_outlier_count']:,})",
    )
    o3.metric(
        "Purchases Lost if Dropped",
        f"{prep['purchases_lost_pct']:.2f}% ({prep['purchases_lost_count']:,})",
    )

    st.dataframe(prep["iqr_df"], width="stretch", hide_index=True)
    st.markdown(
        """
        <div class="info-card">
            <strong>Decision: Why IQR Outliers Are Retained</strong><br><br>
            Because e-commerce browsing features are inherently zero-inflated and strongly right-skewed, the standard
            1.5×IQR rule flags genuine high-intent user behavior as outliers. In particular, <code>PageValues</code>
            has <strong>Q1 = Q3 = 0</strong>, meaning every session with <code>PageValues &gt; 0</code>—which accounts
            for <strong>80.61%</strong> of all purchases—is labeled as an outlier. Dropping IQR-flagged rows across all
            10 numeric features would eliminate <strong>1,718 of the 1,908 purchasing sessions (90.04%)</strong>,
            severely damaging the classifier. Therefore, and because Random Forest splits are naturally robust to
            extreme values, <strong>all sessions are kept intact</strong>.
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("---")

    # -------------------------------------------------------------------------
    # Section 5: Scale Check & Data Leakage Prevention
    # -------------------------------------------------------------------------
    st.subheader("5. Scale Check & Data Leakage Prevention")
    col_scale, col_scale_text = st.columns([1.4, 1.0])

    with col_scale:
        st.markdown("**Value Ranges of the 10 Numeric Predictors (Sorted by Range)**")
        st.dataframe(prep["scale_df"], width="stretch", hide_index=True)

    with col_scale_text:
        st.markdown(
            """
            <div class="info-card">
                <strong>Scale Check Decision (Random Forest vs. kNN)</strong><br><br>
                The numeric predictors span vastly different scales: <code>BounceRates</code> and
                <code>ExitRates</code> lie within <strong>[0.00, 0.20]</strong>, whereas
                <code>ProductRelated_Duration</code> reaches <strong>63,973.52 seconds</strong>—a scale ratio of
                nearly <strong>320,000×</strong>. If we used a distance-based algorithm such as <strong>k-Nearest
                Neighbors (kNN)</strong> in Tab 5, large-range duration features would dominate distance calculations,
                making normalization or standardization mandatory. However, because we will train a tree-based
                <strong>Random Forest</strong> classifier—which splits each feature independently via threshold rules
                and aggregates predictions by majority vote—<strong>feature scaling is not required</strong>.
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.warning(
        "**Data Leakage Prevention Rule:** The tables and One-Hot Encoding preview shown in Tab 3 are strictly for "
        "**data exploration and explanation**. In Tabs 4, 5, and 6, the dataset is first split into training and test "
        "sets (`train_test_split` with `stratify=y`), and every data-dependent transformation (such as "
        "`OneHotEncoder(handle_unknown='ignore')`) is fitted **exclusively on the training set (`X_train`)** inside a "
        "`scikit-learn` `Pipeline`, then applied unchanged via `.transform()` / `.predict()` to both the test set "
        "(`X_test`) and live user inputs in Tab 6."
    )


# -----------------------------------------------------------------------------
# Shared Leakage-Free Modeling Helpers (Used in Tabs 4, 5, and 6)
# -----------------------------------------------------------------------------
def prepare_model_inputs(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Extract predictors (with categoricals as str) and binary target without mutating raw data."""
    X = df[FEATURE_COLS].copy()
    for col in CATEGORICAL_COLS:
        X[col] = X[col].astype(str)
    y = df[TARGET_COL].astype(bool)
    return X, y


def build_rf_pipeline(selected_cols: list[str], n_estimators: int = 200) -> Pipeline:
    """Build a leakage-free ColumnTransformer + RandomForestClassifier pipeline."""
    num_sub = [col for col in selected_cols if col in NUMERIC_COLS]
    cat_sub = [col for col in selected_cols if col in CATEGORICAL_COLS]
    transformers = []
    if num_sub:
        transformers.append(("num", "passthrough", num_sub))
    if cat_sub:
        transformers.append(
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_sub)
        )
    preprocessor = ColumnTransformer(transformers=transformers)
    return Pipeline(
        [
            ("preprocessor", preprocessor),
            ("classifier", RandomForestClassifier(n_estimators=n_estimators, random_state=42)),
        ]
    )


@st.cache_resource
def train_full_rf_bundle(df: pd.DataFrame) -> dict:
    """Perform a single stratified 80/20 split, fit the full 17-feature RF pipeline on X_train, and evaluate on X_test."""
    X, y = prepare_model_inputs(df)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
    pipeline = build_rf_pipeline(FEATURE_COLS, n_estimators=200)
    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_test)
    test_accuracy = float(accuracy_score(y_test, y_pred))
    test_error_rate = 1.0 - test_accuracy
    baseline_accuracy = float((~y).mean())
    cm = confusion_matrix(y_test, y_pred, labels=[False, True])
    tn, fp, fn, tp = (int(v) for v in cm.ravel())

    prec, rec, f1, supp = precision_recall_fscore_support(
        y_test, y_pred, labels=[False, True], zero_division=0
    )
    class_metrics_df = pd.DataFrame(
        {
            "Class": ["No Purchase (False)", "Purchase (True)"],
            "Precision (%)": (prec * 100).round(2),
            "Recall (%)": (rec * 100).round(2),
            "F1-Score (%)": (f1 * 100).round(2),
            "Support": supp.astype(int),
        }
    )
    n_encoded_features = int(
        pipeline.named_steps["preprocessor"].transform(X_train.iloc[:1]).shape[1]
    )

    return {
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "pipeline": pipeline,
        "y_pred": y_pred,
        "test_accuracy": test_accuracy,
        "test_error_rate": test_error_rate,
        "baseline_accuracy": baseline_accuracy,
        "cm": cm,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
        "class_metrics_df": class_metrics_df,
        "n_encoded_features": n_encoded_features,
    }


# -----------------------------------------------------------------------------
# Tab 4: Feature Importance & Selection
# -----------------------------------------------------------------------------
@st.cache_data
def compute_feature_importance_artifacts(df: pd.DataFrame) -> dict:
    """Compute RF importance, numeric correlations, and Full vs. Top-k comparisons strictly from X_train."""
    bundle = train_full_rf_bundle(df)
    X_train = bundle["X_train"]
    X_test = bundle["X_test"]
    y_train = bundle["y_train"]
    y_test = bundle["y_test"]
    rf_pipe = bundle["pipeline"]

    # 1. Extract and aggregate Random Forest Gini importances (fitted on X_train only)
    pre = rf_pipe.named_steps["preprocessor"]
    clf = rf_pipe.named_steps["classifier"]
    ohe_names = list(pre.named_transformers_["cat"].get_feature_names_out(CATEGORICAL_COLS))
    encoded_names = NUMERIC_COLS + ohe_names
    importances = clf.feature_importances_

    raw_imp_df = pd.DataFrame(
        {"Encoded Feature": encoded_names, "Importance (%)": importances * 100}
    ).sort_values("Importance (%)", ascending=False)
    top_ohe_df = (
        raw_imp_df[raw_imp_df["Encoded Feature"].isin(ohe_names)]
        .head(5)
        .reset_index(drop=True)
    )

    agg_map = {col: 0.0 for col in FEATURE_COLS}
    for name, imp in zip(encoded_names, importances):
        if name in NUMERIC_COLS:
            agg_map[name] += float(imp)
        else:
            for cat_col in CATEGORICAL_COLS:
                if name.startswith(f"{cat_col}_"):
                    agg_map[cat_col] += float(imp)
                    break

    rf_agg_df = (
        pd.DataFrame(
            [
                {
                    "Feature": col,
                    "Type": "Numeric" if col in NUMERIC_COLS else "Categorical",
                    "Importance": round(val, 4),
                    "Importance (%)": round(val * 100, 2),
                }
                for col, val in agg_map.items()
            ]
        )
        .sort_values("Importance", ascending=False)
        .reset_index(drop=True)
    )
    rf_agg_df.insert(0, "Rank", range(1, len(rf_agg_df) + 1))

    # 2. Point-biserial / Pearson correlation of 10 numeric features with Revenue on X_train only
    y_train_int = y_train.astype(int)
    corr_df = (
        pd.DataFrame(
            [
                {
                    "Feature": col,
                    "Correlation (r)": float(X_train[col].corr(y_train_int)),
                    "|r|": abs(float(X_train[col].corr(y_train_int))),
                }
                for col in NUMERIC_COLS
            ]
        )
        .sort_values("|r|", ascending=False)
        .reset_index(drop=True)
    )
    corr_df.insert(0, "Corr Rank", range(1, len(corr_df) + 1))

    rf_num_only = rf_agg_df[rf_agg_df["Type"] == "Numeric"].copy().reset_index(drop=True)
    rf_num_only["RF Num Rank"] = range(1, len(rf_num_only) + 1)
    compare_df = corr_df.merge(
        rf_num_only[["Feature", "RF Num Rank", "Rank", "Importance (%)"]],
        on="Feature",
    ).rename(columns={"Rank": "RF Overall Rank", "Importance (%)": "RF Imp (%)"})
    compare_df["Correlation (r)"] = compare_df["Correlation (r)"].round(4)

    # 3. Feature Selection comparison: Full 17 vs. Top 8 vs. Top 5 (ranked strictly on X_train)
    ordered_features = list(rf_agg_df["Feature"])
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    fs_rows = []
    for label, k in [
        ("All Features (Full 17)", 17),
        ("Top 8 Features", 8),
        ("Top 5 Features", 5),
    ]:
        sel = ordered_features[:k]
        if k == 17:
            pipe_eval = rf_pipe
        else:
            pipe_eval = build_rf_pipeline(sel, n_estimators=200)
            pipe_eval.fit(X_train[sel], y_train)
        test_acc = accuracy_score(y_test, pipe_eval.predict(X_test[sel]))
        n_enc = int(pipe_eval.named_steps["preprocessor"].transform(X_train[sel].iloc[:1]).shape[1])
        cv_scores = cross_val_score(
            build_rf_pipeline(sel, n_estimators=100),
            X_train[sel],
            y_train,
            cv=cv,
            scoring="accuracy",
        )
        fs_rows.append(
            {
                "Feature Set": label,
                "Raw Cols": k,
                "Encoded Cols": n_enc,
                "5-Fold CV Acc (Train %)": round(float(cv_scores.mean()) * 100, 2),
                "Test Accuracy (%)": round(float(test_acc) * 100, 2),
                "Test Error (%)": round((1.0 - float(test_acc)) * 100, 2),
            }
        )

    return {
        "n_train": len(X_train),
        "n_test": len(X_test),
        "train_purchase_pct": float(y_train.mean() * 100),
        "rf_agg_df": rf_agg_df,
        "top_ohe_df": top_ohe_df,
        "corr_df": corr_df,
        "compare_df": compare_df[
            ["Corr Rank", "RF Num Rank", "RF Overall Rank", "Feature", "Correlation (r)", "RF Imp (%)"]
        ],
        "fs_compare_df": pd.DataFrame(fs_rows),
        "top5_features": ordered_features[:5],
        "top8_features": ordered_features[:8],
    }


def render_tab4_feature_importance(df: pd.DataFrame) -> None:
    """Render Tab 4: Training-set-only RF importance, correlation comparison, feature selection, and PCA decision."""
    st.header("4. Feature Importance & Selection")
    st.caption(
        "Evaluating which predictors contribute most to purchase classification using strictly the stratified "
        "80% training set (X_train) to prevent data leakage."
    )

    fi = compute_feature_importance_artifacts(df)

    # Top KPI strip
    f1, f2, f3, f4 = st.columns(4)
    f1.metric("Training Set Used (80%)", f"{fi['n_train']:,} rows")
    f2.metric("Held-Out Test Set (20%)", f"{fi['n_test']:,} rows")
    f3.metric("#1 Feature (Both Methods)", "PageValues")
    f4.metric("Selected for Tab 5", "All 17 features")

    st.info(
        f"**Leakage-Free Protocol:** Data were split first via `train_test_split(test_size=0.20, random_state=42, "
        f"stratify=y)`. All Random Forest importances, correlation scores, and 5-fold cross-validation checks below "
        f"were computed **exclusively on the {fi['n_train']:,} training rows** "
        f"(purchase rate: {fi['train_purchase_pct']:.2f}%)."
    )

    # -------------------------------------------------------------------------
    # Section 1: Main Method (Embedded) — Random Forest Feature Importance
    # -------------------------------------------------------------------------
    st.subheader("1. Embedded Method — Random Forest Feature Importance (Training Set Only)")
    col_rf_chart, col_rf_table = st.columns([1.45, 1.0])

    with col_rf_chart:
        with sns.axes_style("whitegrid"):
            fig_rf, ax_rf = plt.subplots(figsize=(8.2, 6.0))
            plot_rf = fi["rf_agg_df"].iloc[::-1]
            bar_colors = [ACCENT_COLOR if t == "Numeric" else PRIMARY_COLOR for t in plot_rf["Type"]]
            bars_rf = ax_rf.barh(
                plot_rf["Feature"],
                plot_rf["Importance (%)"],
                color=bar_colors,
                edgecolor="#222222",
                linewidth=0.5,
            )
            ax_rf.set_title(
                "Random Forest Feature Importance (Training Set Only)",
                fontsize=12,
                fontweight="bold",
                pad=12,
            )
            ax_rf.set_xlabel("Relative Importance (%) — Aggregated to 17 Original Features")
            ax_rf.set_ylabel("Feature")
            ax_rf.set_xlim(0, float(plot_rf["Importance (%)"].max()) * 1.18)
            for bar, val in zip(bars_rf, plot_rf["Importance (%)"]):
                ax_rf.text(
                    val + 0.5,
                    bar.get_y() + bar.get_height() / 2,
                    f"{val:.2f}%",
                    va="center",
                    fontsize=8.5,
                    fontweight="bold",
                )
            ax_rf.legend(
                handles=[
                    Patch(facecolor=ACCENT_COLOR, edgecolor="#222222", label="Numeric (10)"),
                    Patch(facecolor=PRIMARY_COLOR, edgecolor="#222222", label="Categorical — Summed One-Hot (7)"),
                ],
                loc="lower right",
            )
            ax_rf.spines["top"].set_visible(False)
            ax_rf.spines["right"].set_visible(False)
            fig_rf.tight_layout()
            st.pyplot(fig_rf)
            plt.close(fig_rf)

    with col_rf_table:
        st.markdown("**Ranked Feature Importances (Aggregated to 17 Features)**")
        st.dataframe(fi["rf_agg_df"], width="stretch", hide_index=True, height=420)
        with st.expander("Top 5 Individual One-Hot Categorical Indicators"):
            top_ohe_display = fi["top_ohe_df"].copy()
            top_ohe_display["Importance (%)"] = top_ohe_display["Importance (%)"].round(2)
            st.dataframe(top_ohe_display, width="stretch", hide_index=True)
            st.caption("`Month_Nov` leads all categorical indicators (1.85%), reflecting seasonal peak purchasing.")

    st.markdown("---")

    # -------------------------------------------------------------------------
    # Section 2: Complementary Method (Filter) — Correlation with Revenue
    # -------------------------------------------------------------------------
    st.subheader("2. Filter Method — Numeric Correlation with Target (`Revenue`) & Method Comparison")
    col_corr_chart, col_corr_table = st.columns([1.35, 1.0])

    with col_corr_chart:
        with sns.axes_style("whitegrid"):
            fig_c, ax_c = plt.subplots(figsize=(8.0, 4.9))
            plot_c = fi["corr_df"].iloc[::-1]
            c_colors = [ACCENT_COLOR if r >= 0 else "#E76F51" for r in plot_c["Correlation (r)"]]
            bars_c = ax_c.barh(
                plot_c["Feature"],
                plot_c["Correlation (r)"],
                color=c_colors,
                edgecolor="#222222",
                linewidth=0.5,
            )
            ax_c.axvline(0, color="#333333", linewidth=1.0)
            ax_c.set_title(
                "Correlation of Numeric Predictors with Revenue (Training Set Only)",
                fontsize=11.5,
                fontweight="bold",
                pad=12,
            )
            ax_c.set_xlabel("Point-Biserial / Pearson Correlation (r)")
            ax_c.set_ylabel("Numeric Feature")
            ax_c.set_xlim(-0.32, 0.64)
            for bar, r_val in zip(bars_c, plot_c["Correlation (r)"]):
                offset = 0.014 if r_val >= 0 else -0.014
                ha = "left" if r_val >= 0 else "right"
                ax_c.text(
                    r_val + offset,
                    bar.get_y() + bar.get_height() / 2,
                    f"{r_val:+.3f}",
                    va="center",
                    ha=ha,
                    fontsize=9,
                    fontweight="bold",
                )
            ax_c.legend(
                handles=[
                    Patch(facecolor=ACCENT_COLOR, edgecolor="#222222", label="Positive (higher → more purchases)"),
                    Patch(facecolor="#E76F51", edgecolor="#222222", label="Negative (higher → fewer purchases)"),
                ],
                loc="center right",
                bbox_to_anchor=(0.99, 0.38),
            )
            ax_c.spines["top"].set_visible(False)
            ax_c.spines["right"].set_visible(False)
            fig_c.tight_layout()
            st.pyplot(fig_c)
            plt.close(fig_c)

    with col_corr_table:
        st.markdown("**Rank Comparison (10 Numeric Features: Correlation vs. RF)**")
        st.dataframe(fi["compare_df"], width="stretch", hide_index=True, height=390)

    st.markdown(
        """
        <div class="info-card">
            <strong>Method Choice &amp; Ranking Interpretation</strong><br><br>
            Because our dataset combines 10 numeric and 7 nominal categorical variables (expanding to 75 One-Hot
            columns), wrapper methods such as Recursive Feature Elimination (RFE) are computationally expensive. We
            therefore selected an embedded method—<strong>Random Forest Feature Importance</strong>—as our primary
            technique to evaluate mixed data types and non-linear interactions in a single pass, and paired it with
            filter-based <strong>Correlation Analysis</strong> on the 10 numeric features for cross-method comparison
            (both fitted strictly on the 9,864 training sessions). Both methods fully agree on the top two predictors:
            <code>PageValues</code> (RF <strong>32.06%</strong>, <strong>r = +0.5033</strong>) leads by a wide margin,
            followed by <code>ExitRates</code> (RF <strong>8.15%</strong>, <strong>r = -0.2127</strong>)—directly
            confirming our Tab 2 Scatter Plot and Histogram observations.<br><br>
            Two notable divergences highlight why combining methods is informative: <code>ProductRelated_Duration</code>
            ranks 5th in linear correlation but climbs to <strong>3rd (8.11%)</strong> in Random Forest because decision
            trees capture non-linear duration thresholds more effectively, whereas <code>BounceRates</code> ranks 4th in
            correlation but drops to <strong>6th among numeric features (9th overall, 5.10%)</strong> in Random Forest
            due to its strong redundancy with <code>ExitRates</code> (<strong>r = +0.9130</strong> from Tab 3). Among
            categorical features, <code>Month</code> stands out in <strong>5th place overall (5.71%)</strong>—driven
            chiefly by <code>Month_Nov</code> (<strong>1.85%</strong>, reflecting November peak-season purchasing)—while
            <code>SpecialDay</code> (<strong>0.43%</strong>), <code>VisitorType</code> (<strong>1.61%</strong>), and
            <code>Weekend</code> (<strong>1.63%</strong>) contribute the least.
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("---")

    # -------------------------------------------------------------------------
    # Section 3: Feature Selection Comparison (Full 17 vs. Top 8 vs. Top 5)
    # -------------------------------------------------------------------------
    st.subheader("3. Feature Selection Evaluation (Full 17 vs. Top 8 vs. Top 5)")
    col_fs_table, col_fs_text = st.columns([1.35, 1.0])

    with col_fs_table:
        st.dataframe(fi["fs_compare_df"], width="stretch", hide_index=True)
        st.caption(f"**Top 5 Features:** {', '.join(fi['top5_features'])}")
        st.caption(f"**Top 8 Features:** {', '.join(fi['top8_features'])}")

    with col_fs_text:
        st.markdown(
            """
            <div class="info-card">
                <strong>Feature Selection Decision for Tab 5</strong><br><br>
                Comparing subsets selected strictly from the training-set ranking shows that even the <strong>Top 5
                features</strong> compress 75 encoded columns down to 14 while matching the full model's test accuracy
                (<strong>89.58%</strong>). However, choosing a feature subset based on test-set scores would introduce
                subtle selection leakage; we therefore base our decision on <strong>5-fold cross-validation accuracy on
                the training set</strong>. Because <strong>All 17 Features</strong> achieves the highest training CV
                accuracy (<strong>90.23%</strong> vs. 89.85% for Top 8 and 89.60% for Top 5) and Random Forest handles
                all 75 encoded columns efficiently, we retain the <strong>full 17-feature set</strong> for Tab 5 and
                Tab 6.
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("---")

    # -------------------------------------------------------------------------
    # Section 4: Dimensionality Reduction Decision (PCA)
    # -------------------------------------------------------------------------
    st.subheader("4. Dimensionality Reduction Decision (Why PCA Is Not Applied)")
    st.markdown(
        """
        <div class="info-card">
            <strong>PCA Justification</strong><br><br>
            Principal Component Analysis (PCA) is designed to compress large numbers of standardized, highly correlated
            numeric variables into synthetic linear combinations (<code>PC1</code>, <code>PC2</code>, …). Because our
            dataset is moderate in size and mixes 10 numeric with 7 nominal categorical variables, dimensionality
            reduction is not technically necessary. Equally important, preserving the original variables
            (<code>PageValues</code>, <code>ExitRates</code>, <code>ProductRelated</code>, <code>Month</code>) ensures
            clear business interpretability for e-commerce stakeholders and intuitive user inputs in Tab 6; therefore,
            <strong>PCA was not applied</strong>.
        </div>
        """,
        unsafe_allow_html=True,
    )


# -----------------------------------------------------------------------------
# Tab 5: Classification Model
# -----------------------------------------------------------------------------
def render_tab5_model(model_bundle: dict) -> None:
    """Render Tab 5: Leakage-free Random Forest pipeline, algorithm justification, test metrics, and confusion matrix."""
    st.header("5. Classification Model")
    st.caption(
        "Training and evaluating a leakage-free Random Forest classifier on all 17 predictors using a single "
        "stratified 80/20 train/test split and a scikit-learn Pipeline."
    )

    X_train = model_bundle["X_train"]
    X_test = model_bundle["X_test"]
    y_train = model_bundle["y_train"]
    y_test = model_bundle["y_test"]
    acc_pct = model_bundle["test_accuracy"] * 100
    err_pct = model_bundle["test_error_rate"] * 100
    base_pct = model_bundle["baseline_accuracy"] * 100
    gain_pp = acc_pct - base_pct
    tn = model_bundle["tn"]
    fp = model_bundle["fp"]
    fn = model_bundle["fn"]
    tp = model_bundle["tp"]

    # -------------------------------------------------------------------------
    # Section 1: Model Setup (Left) & Test Performance Beside Model Area (Right)
    # -------------------------------------------------------------------------
    col_model, col_perf = st.columns([1.45, 1.0])

    with col_model:
        st.subheader("1. Train/Test Split & Leakage-Free Pipeline")
        split_df = pd.DataFrame(
            [
                {
                    "Partition": "Training Set (80%)",
                    "Sessions": len(X_train),
                    "No Purchase (False)": int((~y_train).sum()),
                    "Purchase (True)": int(y_train.sum()),
                    "Purchase Rate (%)": round(float(y_train.mean() * 100), 2),
                },
                {
                    "Partition": "Test Set (20%)",
                    "Sessions": len(X_test),
                    "No Purchase (False)": int((~y_test).sum()),
                    "Purchase (True)": int(y_test.sum()),
                    "Purchase Rate (%)": round(float(y_test.mean() * 100), 2),
                },
            ]
        )
        st.dataframe(split_df, width="stretch", hide_index=True)

        st.markdown(
            f"""
            <div class="info-card">
                <strong>Leakage-Free Pipeline Architecture (Full 17 Features)</strong><br><br>
                <ul>
                    <li><strong>Stratified Split:</strong> <code>train_test_split(test_size=0.20, random_state=42, stratify=y)</code>
                    preserves the exact 84.5% / 15.5% class ratio in both sets before any model fitting occurs.</li>
                    <li><strong>Preprocessing (<code>ColumnTransformer</code>):</strong> Passes the 10 numeric predictors unchanged
                    (<code>"passthrough"</code>) and fits <code>OneHotEncoder(handle_unknown="ignore")</code> on the 7 categorical
                    predictors <strong>exclusively on <code>X_train</code></strong>, producing
                    <strong>{model_bundle['n_encoded_features']} encoded features</strong>.</li>
                    <li><strong>Scale Decision (Ref. Tab 3):</strong> Per our Tab 3 Scale Check, normalization/standardization is
                    intentionally omitted because tree-based Random Forest splits are unaffected by feature scales.</li>
                    <li><strong>Classifier:</strong> <code>RandomForestClassifier(n_estimators=200, random_state=42)</code>
                    trained inside the same <code>Pipeline</code> (reused identically for Tab 6 live predictions).</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.subheader("2. Algorithm Choice — Why Random Forest over kNN?")
        st.markdown(
            """
            <div class="info-card">
                <strong>Justification for Choosing Random Forest (vs. k-Nearest Neighbors)</strong><br><br>
                <ul>
                    <li><strong>High-Dimensional Sparse Space:</strong> One-Hot Encoding the 7 nominal predictors expands the
                    feature matrix to <strong>75 columns</strong> (65 binary 0/1 indicators). Distance-based kNN degrades in
                    high-dimensional sparse spaces (curse of dimensionality), whereas Random Forest selects informative
                    splits naturally.</li>
                    <li><strong>Robustness to Skewness &amp; Outliers:</strong> E-commerce browsing counts and durations are
                    heavily right-skewed with genuine high-value outliers retained from Tab 3; Random Forest splits depend on
                    rank order rather than Euclidean distance, making it far more resilient.</li>
                    <li><strong>Non-Linear Feature Interactions:</strong> Decision-tree ensembles naturally capture
                    conditional shopping patterns (such as low <code>ExitRates</code> combined with positive
                    <code>PageValues</code> in peak months like November).</li>
                    <li><strong>Scale Invariance:</strong> Unlike kNN, Random Forest requires no feature scaling despite the
                    ~320,000× range gap between <code>BounceRates</code> and <code>ProductRelated_Duration</code>.</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with col_perf:
        st.subheader("Test-Set Performance")
        p1, p2 = st.columns(2)
        p1.metric("Test Accuracy", f"{acc_pct:.2f}%")
        p2.metric("Test Error Rate", f"{err_pct:.2f}%")

        p3, p4 = st.columns(2)
        p3.metric("Baseline Accuracy", f"{base_pct:.2f}%")
        p4.metric("Gain vs. Baseline", f"+{gain_pp:.2f} pp")

        st.caption(
            f"Correctly classified **{tn + tp:,} / {len(y_test):,}** unseen test sessions "
            f"(**{fp + fn:,}** errors). Compared to the {base_pct:.2f}% majority-class baseline, "
            f"the model improves accuracy by **+{gain_pp:.2f} percentage points**."
        )

        st.markdown("**Per-Class Test Metrics**")
        st.dataframe(model_bundle["class_metrics_df"], width="stretch", hide_index=True)

        st.info(
            "**Honest Imbalance Note:** On an imbalanced dataset (84.53% No Purchase vs. 15.47% Purchase), "
            "overall accuracy alone does not tell the whole story. While `Purchase (True)` achieves solid "
            "**75.93% precision**, its **47.91% recall** shows that roughly half of actual buyers are missed at "
            "the default 0.50 probability threshold."
        )

    st.markdown("---")

    # -------------------------------------------------------------------------
    # Section 3: Confusion Matrix Heatmap & E-Commerce Error Interpretation
    # -------------------------------------------------------------------------
    st.subheader("3. Test-Set Confusion Matrix & Error Analysis")
    col_cm, col_cm_text = st.columns([1.25, 1.0])

    with col_cm:
        cm = model_bundle["cm"]
        total_test = len(y_test)
        quad_labels = [["TN", "FP"], ["FN", "TP"]]
        annot_matrix = np.empty_like(cm, dtype=object)
        for r in range(2):
            for c in range(2):
                val = int(cm[r, c])
                pct = (val / total_test) * 100
                annot_matrix[r, c] = f"{quad_labels[r][c]}\n{val:,}\n({pct:.2f}%)"

        fig_cm, ax_cm = plt.subplots(figsize=(6.2, 4.6))
        sns.heatmap(
            cm,
            annot=annot_matrix,
            fmt="",
            cmap="YlGnBu",
            cbar=True,
            square=True,
            linewidths=1.0,
            linecolor="white",
            xticklabels=["No Purchase (False)", "Purchase (True)"],
            yticklabels=["No Purchase (False)", "Purchase (True)"],
            annot_kws={"fontsize": 11, "fontweight": "bold"},
            ax=ax_cm,
        )
        ax_cm.set_title("Confusion Matrix — Held-Out Test Set (n = 2,466)", fontsize=12, fontweight="bold", pad=12)
        ax_cm.set_xlabel("Predicted Label", fontsize=11)
        ax_cm.set_ylabel("Actual Label", fontsize=11)
        fig_cm.tight_layout()
        st.pyplot(fig_cm)
        plt.close(fig_cm)

    with col_cm_text:
        st.markdown(
            f"""
            <div class="info-card">
                <strong>Confusion Matrix Interpretation (E-Commerce Perspective)</strong><br><br>
                Across the <strong>{total_test:,}</strong> held-out test sessions, the model correctly identifies
                <strong>{tn:,}</strong> non-purchasing sessions (<strong>TN</strong>) and <strong>{tp:,}</strong>
                purchasing sessions (<strong>TP</strong>), while producing <strong>{fp:,} False Positives</strong>
                and <strong>{fn:,} False Negatives</strong>. Because non-purchasing sessions dominate the dataset,
                False Negatives (<strong>{fn}</strong> missed real buyers) noticeably outnumber False Positives
                (<strong>{fp}</strong> non-buyers flagged as buyers). In an e-commerce setting, a low False Positive
                count keeps promotional costs under control (<strong>75.93% precision</strong> when targeting predicted
                buyers), whereas the {fn} False Negatives represent missed opportunities to convert real shoppers with
                timely checkout nudges or cart reminders—a trade-off that a business could tune by lowering the
                prediction threshold below 0.50.
            </div>
            """,
            unsafe_allow_html=True,
        )


# -----------------------------------------------------------------------------
# Tab 6: Make a Prediction
# -----------------------------------------------------------------------------
MONTH_ORDER = ["Feb", "Mar", "May", "June", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


def _sorted_code_options(series: pd.Series) -> list[str]:
    """Return integer-coded categorical values sorted numerically as strings."""
    unique_vals = series.astype(str).unique().tolist()
    return sorted(unique_vals, key=lambda v: int(v) if v.isdigit() else v)


def render_tab6_prediction(model_bundle: dict) -> None:
    """Render Tab 6: Interactive prediction form using the exact trained Pipeline from Tab 5."""
    st.header("6. Make a Prediction")
    st.caption(
        "Enter browsing session attributes below to predict whether the visit will end in a purchase (`Revenue`). "
        "Your input is processed by the exact leakage-free Random Forest Pipeline fitted on `X_train` in Tab 5."
    )

    X_train = model_bundle["X_train"]
    pipeline = model_bundle["pipeline"]
    acc_pct = model_bundle["test_accuracy"] * 100
    err_pct = model_bundle["test_error_rate"] * 100
    base_pct = model_bundle["baseline_accuracy"] * 100

    # Leakage-free default values derived strictly from the training set (X_train)
    num_medians = {col: float(X_train[col].median()) for col in NUMERIC_COLS}
    cat_modes = {col: str(X_train[col].mode().iloc[0]) for col in CATEGORICAL_COLS}

    month_options = [m for m in MONTH_ORDER if m in set(X_train["Month"].astype(str).unique())]
    visitor_options = sorted(X_train["VisitorType"].astype(str).unique().tolist())
    weekend_options = ["False", "True"]
    os_options = _sorted_code_options(X_train["OperatingSystems"])
    browser_options = _sorted_code_options(X_train["Browser"])
    region_options = _sorted_code_options(X_train["Region"])
    traffic_options = _sorted_code_options(X_train["TrafficType"])

    # Interactive Form: Top 5 features visible upfront + remaining 12 inside collapsed expander
    with st.form("prediction_form"):
        st.subheader("Key Session Indicators (Top 5 Most Influential Features)")
        st.caption(
            "Ranked #1–#5 by Random Forest Feature Importance in Tab 4. Adjust these key values or open the "
            "optional section below to customize all 17 predictors."
        )

        r1c1, r1c2, r1c3 = st.columns(3)
        with r1c1:
            page_values = st.number_input(
                "PageValues (#1)",
                min_value=0.0,
                max_value=400.0,
                value=round(num_medians["PageValues"], 2),
                step=1.0,
                key="pred_page_values",
                help="Average Google Analytics value of pages visited before conversion (0 = no cart/checkout-value pages visited; > 0 strongly signals purchase intent).",
            )
        with r1c2:
            exit_rates = st.slider(
                "ExitRates (#2)",
                min_value=0.0,
                max_value=0.20,
                value=round(num_medians["ExitRates"], 4),
                step=0.001,
                format="%.3f",
                key="pred_exit_rates",
                help="Average exit rate of visited pages (0.000 to 0.200). Lower exit rates indicate deeper engagement; values >= 0.10 rarely convert.",
            )
        with r1c3:
            month = st.selectbox(
                "Month (#5)",
                options=month_options,
                index=month_options.index(cat_modes["Month"]),
                key="pred_month",
                help="Month of the browsing session (November has the highest historical purchase rate at 25.35%).",
            )

        r2c1, r2c2 = st.columns(2)
        with r2c1:
            product_related_duration = st.number_input(
                "ProductRelated_Duration — seconds (#3)",
                min_value=0.0,
                max_value=70000.0,
                value=round(num_medians["ProductRelated_Duration"], 1),
                step=30.0,
                key="pred_product_duration",
                help="Total time spent on product-related pages in seconds (training median ≈ 600s; buyers typically spend ~1,110s).",
            )
        with r2c2:
            product_related = st.number_input(
                "ProductRelated — page count (#4)",
                min_value=0,
                max_value=750,
                value=int(round(num_medians["ProductRelated"])),
                step=1,
                key="pred_product_pages",
                help="Number of product-related pages visited during the session (training median = 18; buyers median = 29).",
            )

        with st.expander("Other Session Details (12 features — optional to adjust)", expanded=False):
            st.caption(
                "Pre-filled with training-set (`X_train`) medians for numeric features and modes for categorical features."
            )
            e1, e2, e3 = st.columns(3)
            with e1:
                administrative = st.number_input(
                    "Administrative (pages)",
                    min_value=0,
                    max_value=50,
                    value=int(round(num_medians["Administrative"])),
                    step=1,
                    key="pred_administrative",
                    help="Number of account/administrative pages visited.",
                )
                administrative_duration = st.number_input(
                    "Administrative_Duration (sec)",
                    min_value=0.0,
                    max_value=5000.0,
                    value=round(num_medians["Administrative_Duration"], 1),
                    step=10.0,
                    key="pred_administrative_duration",
                    help="Total time spent on administrative pages (seconds).",
                )
                informational = st.number_input(
                    "Informational (pages)",
                    min_value=0,
                    max_value=50,
                    value=int(round(num_medians["Informational"])),
                    step=1,
                    key="pred_informational",
                    help="Number of informational/FAQ pages visited.",
                )
                informational_duration = st.number_input(
                    "Informational_Duration (sec)",
                    min_value=0.0,
                    max_value=5000.0,
                    value=round(num_medians["Informational_Duration"], 1),
                    step=10.0,
                    key="pred_informational_duration",
                    help="Total time spent on informational pages (seconds).",
                )

            with e2:
                bounce_rates = st.slider(
                    "BounceRates",
                    min_value=0.0,
                    max_value=0.20,
                    value=round(num_medians["BounceRates"], 4),
                    step=0.001,
                    format="%.3f",
                    key="pred_bounce_rates",
                    help="Average Google Analytics bounce rate of visited pages (0.000 to 0.200).",
                )
                special_day = st.slider(
                    "SpecialDay (closeness)",
                    min_value=0.0,
                    max_value=1.0,
                    value=round(num_medians["SpecialDay"], 1),
                    step=0.2,
                    format="%.1f",
                    key="pred_special_day",
                    help="Closeness of the visit date to a special shopping day (0.0 = regular day, 1.0 = on the special day).",
                )
                visitor_type = st.selectbox(
                    "VisitorType",
                    options=visitor_options,
                    index=visitor_options.index(cat_modes["VisitorType"]),
                    key="pred_visitor_type",
                    help="Returning visitor, new visitor, or other.",
                )
                weekend = st.selectbox(
                    "Weekend",
                    options=weekend_options,
                    index=weekend_options.index(cat_modes["Weekend"]),
                    key="pred_weekend",
                    help="Whether the session occurred on a weekend.",
                )

            with e3:
                operating_systems = st.selectbox(
                    "OperatingSystems (ID)",
                    options=os_options,
                    index=os_options.index(cat_modes["OperatingSystems"]),
                    key="pred_os",
                    help="Anonymised visitor operating system category ID.",
                )
                browser = st.selectbox(
                    "Browser (ID)",
                    options=browser_options,
                    index=browser_options.index(cat_modes["Browser"]),
                    key="pred_browser",
                    help="Anonymised visitor web browser category ID.",
                )
                region = st.selectbox(
                    "Region (ID)",
                    options=region_options,
                    index=region_options.index(cat_modes["Region"]),
                    key="pred_region",
                    help="Anonymised geographic region ID.",
                )
                traffic_type = st.selectbox(
                    "TrafficType (ID)",
                    options=traffic_options,
                    index=traffic_options.index(cat_modes["TrafficType"]),
                    key="pred_traffic_type",
                    help="Anonymised traffic source category ID (e.g., direct, banner, campaign).",
                )

        submitted = st.form_submit_button(
            "Predict Purchase Intention",
            type="primary",
            width="stretch",
        )

    st.markdown("---")

    # Prediction Output (Left) & Model Reliability Right Beside It (Right)
    col_result, col_reliability = st.columns([1.45, 1.0])

    with col_result:
        st.subheader("Prediction Result")
        if submitted:
            # Build single-row DataFrame in exact FEATURE_COLS order and dtypes (categoricals as str)
            input_record = {
                "Administrative": int(administrative),
                "Administrative_Duration": float(administrative_duration),
                "Informational": int(informational),
                "Informational_Duration": float(informational_duration),
                "ProductRelated": int(product_related),
                "ProductRelated_Duration": float(product_related_duration),
                "BounceRates": float(bounce_rates),
                "ExitRates": float(exit_rates),
                "PageValues": float(page_values),
                "SpecialDay": float(special_day),
                "Month": str(month),
                "VisitorType": str(visitor_type),
                "Weekend": str(weekend),
                "OperatingSystems": str(operating_systems),
                "Browser": str(browser),
                "Region": str(region),
                "TrafficType": str(traffic_type),
            }
            input_df = pd.DataFrame([input_record], columns=FEATURE_COLS)

            # Predict using the exact trained leakage-free Pipeline (no refitting)
            pred_class = bool(pipeline.predict(input_df)[0])
            probas = pipeline.predict_proba(input_df)[0]
            classes = list(pipeline.classes_)
            prob_false = float(probas[classes.index(False)])
            prob_true = float(probas[classes.index(True)])

            if pred_class:
                st.success(
                    f"**Predicted Outcome: Purchase Expected (`Revenue = True`)** — "
                    f"Estimated purchase probability: **{prob_true * 100:.1f}%**"
                )
            else:
                st.info(
                    f"**Predicted Outcome: No Purchase Expected (`Revenue = False`)** — "
                    f"Estimated non-purchase probability: **{prob_false * 100:.1f}%**"
                )

            st.markdown("**Class Probability Breakdown (`predict_proba`)**")
            st.write(f"Purchase (`Revenue = True`): **{prob_true * 100:.2f}%**")
            st.progress(prob_true)
            st.write(f"No Purchase (`Revenue = False`): **{prob_false * 100:.2f}%**")
            st.progress(prob_false)

            with st.expander("View Submitted Input Sent to the Pipeline (All 17 Features)"):
                st.dataframe(input_df, width="stretch", hide_index=True)
        else:
            st.info(
                "Set the session values above (try increasing **PageValues** above `20` and lowering **ExitRates** "
                "below `0.02` in **Nov** to see a purchase prediction) and click **Predict Purchase Intention**."
            )

    with col_reliability:
        st.subheader("Model Reliability")
        r1, r2 = st.columns(2)
        r1.metric("Test Accuracy", f"{acc_pct:.2f}%")
        r2.metric("Test Error Rate", f"{err_pct:.2f}%")
        st.markdown(
            f"""
            <div class="info-card">
                <strong>How Reliable Is This Prediction?</strong><br><br>
                Predictions come from the <strong>Random Forest Pipeline</strong> trained on 9,864 sessions
                (Full 17 features, leakage-free One-Hot Encoding). On 2,466 unseen test sessions, it achieves
                <strong>{acc_pct:.2f}% accuracy</strong> (<strong>{err_pct:.2f}% error rate</strong>,
                +{acc_pct - base_pct:.2f} pp over the {base_pct:.2f}% baseline), with <strong>75.93% precision</strong>
                and <strong>47.91% recall</strong> on the <code>Purchase (True)</code> class.
            </div>
            """,
            unsafe_allow_html=True,
        )


# -----------------------------------------------------------------------------
# Main Application Entry Point
# -----------------------------------------------------------------------------
def main() -> None:
    df_raw = load_raw_data()
    model_bundle = train_full_rf_bundle(df_raw)
    render_sidebar(df_raw, model_bundle)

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
        render_tab3_preprocessing(df_raw)

    with tab4:
        render_tab4_feature_importance(df_raw)

    with tab5:
        render_tab5_model(model_bundle)

    with tab6:
        render_tab6_prediction(model_bundle)


if __name__ == "__main__":
    main()
