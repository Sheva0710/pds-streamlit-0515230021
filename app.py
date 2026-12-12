# -*- coding: utf-8 -*-
"""Online Shoppers Purchasing Intention — Streamlit Classification App."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st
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
        render_tab3_preprocessing(df_raw)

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
