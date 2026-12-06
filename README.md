# Online Shoppers Purchasing Intention Classifier

**Course:** Programming for Data Science — Term Project  
**Student:** Gürkan Yıldırım  
**Student Number:** `0515230021`  
**Live Streamlit App:** *Will be added right after Streamlit Community Cloud deployment*  
**GitHub Repository:** https://github.com/Sheva0710/pds-streamlit-0515230021

---

## Project Overview

This interactive Streamlit web application walks through an end-to-end data science classification workflow on e-commerce browsing sessions. In modern online retail, roughly 85% of store visits end without a purchase. Predicting whether a visitor session will result in a transaction (`Revenue = True`) enables e-commerce businesses, digital marketing teams, and UX analysts to identify high-intent shoppers, reduce cart abandonment, and optimize promotional campaigns.

### Application Structure (6 Tabs)
1. **Data Overview:** Problem motivation, dataset schema, descriptive statistics (`describe()`), and target class distribution.
2. **Data Visualization:** Box plots, histograms, and scatter plots with interpretations *(in progress)*.
3. **Data Pre-processing:** Missing-value verification, correlation analysis & heatmap, one-hot encoding, outlier inspection, and scale check *(in progress)*.
4. **Feature Importance & Selection:** Training-set-only feature importance ranking and interpretation *(in progress)*.
5. **Classification Model:** Leakage-free `scikit-learn` `Pipeline` with `RandomForestClassifier`, test accuracy, and error rate *(in progress)*.
6. **Make a Prediction:** Interactive user input form applying the exact trained pipeline to predict session outcome and class probabilities *(in progress)*.

---

## Dataset

- **Name:** Online Shoppers Purchasing Intention Dataset (UCI ML Repository, ID: 468)
- **Source:** https://archive.ics.uci.edu/dataset/468/online+shoppers+purchasing+intention+dataset
- **Creators / Donors:** C. O. Sakar, S. O. Polat, M. Katircioglu, and Y. Kastro (2019)
- **License:** Creative Commons Attribution 4.0 International (CC BY 4.0)
- **Size:** 12,330 rows (each row is a distinct, anonymised user session over a 1-year period) × 18 columns (10 numeric predictors, 7 categorical predictors including 4 integer-coded nominal IDs, and 1 binary target `Revenue`)
- **Missing Values:** None (`0` missing values across all columns)
- **Target Balance:** `False` (No Purchase): 10,422 (84.53%) · `True` (Purchase): 1,908 (15.47%)

---

## Repository Structure

```text
pds-streamlit-0515230021/
├── app.py                              # Main Streamlit application
├── requirements.txt                    # Python package dependencies
├── README.md                           # Project documentation, references, and AI Use Statement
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
2. Streamlit Documentation: https://docs.streamlit.io
3. scikit-learn Documentation (`Pipeline`, `ColumnTransformer`, `RandomForestClassifier`): https://scikit-learn.org/stable/
4. pandas Documentation: https://pandas.pydata.org/docs/
5. Matplotlib & Seaborn Documentation: https://matplotlib.org/ · https://seaborn.pydata.org/

---

## AI Use Statement

In accordance with the course academic integrity guidelines, AI assistance used during this project is transparently declared below:

- **Tool Used:** Google Gemini (Antigravity coding assistant).
- **How It Was Used:** Assisted with project planning, verifying dataset requirements and data-leakage rules, drafting Streamlit UI layout scaffolding (`st.tabs`, `st.columns`, `st.metric`), explaining library usage, and reviewing code for compatibility/deprecation issues.
- **Verification & Ownership:** Every design decision, dataset choice, and analytical interpretation was reviewed and approved by the student. All generated code was read through, verified locally with `streamlit run app.py` and automated checks, and checked against the real dataset statistics before committing. *(This section will be updated as remaining tabs are completed.)*
