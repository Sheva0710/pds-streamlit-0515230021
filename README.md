# Online Shoppers Purchasing Intention Classifier

**Course:** Programming for Data Science — Term Project  
**Student:** Gürkan Yıldırım  
**Student Number:** `0515230021`  
**Live Streamlit App:** https://pds-0515230021.streamlit.app/  
**GitHub Repository:** https://github.com/Sheva0710/pds-streamlit-0515230021

---

## Project Overview

This interactive Streamlit web application walks through a complete, leakage-free data science classification workflow on e-commerce browsing sessions. In modern online retail, roughly 85% of store visits end without a purchase. Predicting whether an active browsing session will result in a transaction (`Revenue = True`) enables e-commerce teams, digital marketers, and UX analysts to identify high-intent shoppers, reduce cart abandonment, and allocate promotional budgets more effectively.

### Application Structure (6 Tabs)
1. **1. Data Overview:** Problem statement and real-world relevance, dataset citation and license, unit of observation (1 row = 1 distinct user session), preview (`st.dataframe`), shape (`12,330 × 18`), schema comparing raw vs. semantic data types (highlighting 4 integer-coded nominal IDs), descriptive statistics (`describe()` + skewness), and target class distribution (`84.53%` No Purchase vs. `15.47%` Purchase).
2. **2. Data Visualization:** Three complementary chart types built with Seaborn/Matplotlib—**Box Plot** (`ProductRelated` by `Revenue`), **Histogram** (`ExitRates` with KDE, mean, and median reference lines), and **Scatter Plot** (`ExitRates` vs. `PageValues` colored by `Revenue`)—each paired directly with a 3-sentence analytical and business interpretation.
3. **3. Data Pre-processing:** Missing-value verification (`0` missing values across all 18 columns; no imputation needed), duplicate inspection (`125` zero-duration bounce sessions retained), explicit `category` dtype casting for integer-coded nominal IDs (`Before / After`), numeric **Correlation Heatmap** (`BounceRates`–`ExitRates` `r = +0.9130`, `ProductRelated`–`ProductRelated_Duration` `r = +0.8609`), **One-Hot Encoding** `Before / After` (`17` predictors → `75` encoded features), **IQR Outlier Analysis** (demonstrating that naive IQR filtering would delete `90.04%` of all purchases), **Scale Check** (`~320,000×` range gap; justifying why scaling is not required for Random Forest vs. kNN), and explicit data leakage prevention rules.
4. **4. Feature Importance & Selection:** Computed strictly on the stratified 80% training set (`X_train`, `9,864` sessions) using embedded **Random Forest Feature Importance** (aggregated from 75 One-Hot columns back to the 17 original predictors, plus top individual One-Hot categories led by `Month_Nov`) alongside filter-based **Numeric Correlation Analysis** with `Revenue`. Includes a leakage-free **Full 17 vs. Top 8 vs. Top 5** evaluation (selecting **All 17 Features** based on the highest training 5-fold CV accuracy of `90.23%`) and a clear justification for not applying PCA.
5. **5. Classification Model:** Leakage-free `scikit-learn` `Pipeline` (`ColumnTransformer` passing 10 numerics unchanged + `OneHotEncoder(handle_unknown="ignore")` on 7 categoricals fitted exclusively on `X_train`, followed by `RandomForestClassifier(n_estimators=200, random_state=42)`). Explains the choice of Random Forest over kNN, reports persistent **Test Accuracy (`89.58%`)** and **Test Error Rate (`10.42%`)** in both the sidebar and beside the model area, compares against the `84.53%` majority-class baseline (`+5.05 pp`), and analyzes the test-set **Confusion Matrix** (`TN = 2,026`, `FP = 58`, `FN = 199`, `TP = 183`) from an e-commerce perspective.
6. **6. Make a Prediction:** Interactive `st.form` surfacing the **Top 5 most influential features** (`PageValues`, `ExitRates`, `Month`, `ProductRelated_Duration`, `ProductRelated`) upfront and placing the remaining 12 predictors inside a collapsible expander pre-filled with training-set (`X_train`) medians and modes. Applies the exact trained `Pipeline` (`predict()` and `predict_proba()`) to display the predicted class, visual probability bars, and persistent model reliability metrics (`Test Accuracy` and `Test Error Rate`) directly beside the result.

---

## Model Results Summary (Held-Out Test Set, `n = 2,466`)

| Metric | Value | Notes |
| :--- | :---: | :--- |
| **Algorithm** | `RandomForestClassifier` | 200 trees, `random_state=42`, Full 17 features (`75` encoded) |
| **Train / Test Split** | 80% / 20% (`9,864` / `2,466`) | Stratified (`stratify=y`, `random_state=42`), leakage-free `Pipeline` |
| **Majority-Class Baseline** | 84.53% | Predicting `Revenue = False` for all sessions |
| **Test Accuracy** | **89.58%** | `+5.05 pp` improvement over baseline (`2,209 / 2,466` correct) |
| **Test Error Rate (`1 − Accuracy`)** | **10.42%** | `257 / 2,466` errors (`FP = 58`, `FN = 199`) |
| **Purchase (`True`) Precision / Recall** | 75.93% / 47.91% | `TP = 183`, `TN = 2,026` (default `0.50` threshold) |

---

## Dataset

- **Name:** Online Shoppers Purchasing Intention Dataset (UCI Machine Learning Repository, ID: 468)
- **Source:** https://archive.ics.uci.edu/dataset/468/online+shoppers+purchasing+intention+dataset
- **Creators / Donors:** C. O. Sakar, S. O. Polat, M. Katircioglu, and Y. Kastro (2019)
- **License:** Creative Commons Attribution 4.0 International (CC BY 4.0)
- **Size:** 12,330 rows (each row is a distinct, anonymised user session over a 1-year period) × 18 columns (10 true numeric predictors, 7 nominal categorical predictors including 4 integer-coded IDs, and 1 binary target `Revenue`)
- **Missing Values:** None (`0` missing values across all columns)
- **Target Balance:** `False` (No Purchase): 10,422 (84.53%) · `True` (Purchase): 1,908 (15.47%)

---

## Repository Structure

```text
pds-streamlit-0515230021/
├── app.py                              # Complete 6-tab Streamlit application
├── requirements.txt                    # Python dependencies for local & cloud deployment
├── README.md                           # Project documentation, results, references, and AI Use Statement
├── .gitignore                          # Ignored local/cache files
└── data/
    └── online_shoppers_intention.csv   # UCI #468 dataset (loaded via relative path)
```

---

## How to Run Locally

1. Clone the repository:
   ```bash
   git clone https://github.com/Sheva0710/pds-streamlit-0515230021.git
   cd pds-streamlit-0515230021
   ```
2. *(Optional)* Create and activate a virtual environment:
   ```bash
   python -m venv .venv
   # Windows PowerShell:
   .\.venv\Scripts\Activate.ps1
   # macOS / Linux:
   source .venv/bin/activate
   ```
3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
4. Launch the Streamlit app:
   ```bash
   streamlit run app.py
   ```

---

## References

1. Sakar, C. O., Polat, S. O., Katircioglu, M., & Kastro, Y. (2019). *Real-time prediction of online shoppers' purchasing intention using multilayer perceptron and LSTM recurrent neural networks.* Neural Computing and Applications, 31(10), 6893–6908. Dataset hosted at UCI Machine Learning Repository: https://archive.ics.uci.edu/dataset/468/online+shoppers+purchasing+intention+dataset
2. Course Lecture Notes & Code Examples — *YBSB3003 Programming for Data Science* (Assoc. Prof. Elif Kartal, İstanbul University): Data Visualization, Data Pre-processing & Data Leakage, Feature Selection Methods, and PCA.
3. Streamlit Documentation (`st.tabs`, `st.sidebar`, `st.columns`, `st.form`, `st.expander`, `@st.cache_data`, `@st.cache_resource`): https://docs.streamlit.io
4. scikit-learn Documentation (`Pipeline`, `ColumnTransformer`, `OneHotEncoder`, `RandomForestClassifier`, `train_test_split`, `StratifiedKFold`, `confusion_matrix`): https://scikit-learn.org/stable/
5. pandas Documentation: https://pandas.pydata.org/docs/
6. Matplotlib & Seaborn Documentation: https://matplotlib.org/ · https://seaborn.pydata.org/

---

## AI Use Statement

In accordance with the course academic integrity guidelines (Section 6), AI tool assistance used during this project is transparently declared below:

- **Tool Used:** Google Gemini (Antigravity coding assistant).
- **For Which Parts It Was Used:**
  - Reviewing project requirements, verifying dataset suitability, and double-checking data-leakage rules across all 6 tabs.
  - Generating exploratory preview charts and summary tables prior to coding each tab so design and modeling decisions could be evaluated visually and quantitatively.
  - Implementing Streamlit UI layout and visualization/modeling code (`app.py`) aligned with the weekly course methods, fixing visual/compatibility issues (such as metric value wrapping and `width="stretch"`), and editing the student's Turkish interpretation drafts into clear academic English.
- **How the Output Was Checked & Verified:**
  - The student independently chose the topic and dataset, studied the corresponding weekly course materials before designing each tab, made every analytical and modeling decision (selecting charts A1 + B1 + C2, keeping all 17 features based on training-set 5-fold CV, selecting Random Forest over kNN, keeping IQR outliers, and designing the Top-5 + optional 12-feature Tab 6 form), and drafted the analytical interpretations for Tabs 2–4.
  - Every tab was reviewed line by line, verified locally in the browser via `streamlit run app.py`, tested with automated `AppTest` checks (including both `No Purchase` and `Purchase` prediction scenarios in Tab 6), checked against real dataset statistics, committed and pushed manually by the student, and verified live on Streamlit Community Cloud (`https://pds-0515230021.streamlit.app/`).
