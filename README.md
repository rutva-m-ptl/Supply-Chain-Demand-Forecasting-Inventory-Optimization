# End-to-End Supply Chain Analytics & Inventory Optimization

## Project Overview
This project delivers an end-to-end supply chain analytics, machine learning, and business intelligence solution designed to optimize inventory levels, forecast product demand, mitigate stockout risks, and evaluate supplier reliability. The pipeline spans data cleaning and feature engineering in Python, relational querying in MySQL, predictive modeling in Jupyter Notebooks, an interactive web application built with Streamlit, and executive reporting in Power BI.

---

## Business Objectives & Key Features
1. **Sales & Inventory Data Cleaning:** Standardized schema, resolved column ambiguities, calculated daily demand velocity and net profit margins, and exported clean analytical tables.
2. **Multi-Model Demand Forecasting:** Built and evaluated **ARIMA (2,1,2)**, **Holt-Winters Exponential Smoothing**, and **XGBoost Regressor** on daily demand time-series data, achieving **>90% forecasting accuracy** ($1 - \text{MAPE}$).
3. **Stockout Risk Prediction (Machine Learning):** Engineered stockout risk classifications and trained **Random Forest** and **XGBoost Classifiers**, achieving **88.0% test accuracy** (92.3% precision, 88.9% F1-score).
4. **Safety Stock & Reorder Point (ROP) Optimization:** Implemented statistical inventory policies accounting for demand and lead-time variability across configurable service levels (90% to 99%).
5. **Supplier & Logistics Scorecard:** Developed a weighted composite scoring framework (0–100 scale) evaluating defect rates, lead times, and manufacturing costs across 5 suppliers and 3 shipping carriers.
6. **Interactive Streamlit Application & Power BI Dashboard:** Deployed a live simulation and analytics dashboard on Streamlit Community Cloud alongside a multi-page Power BI executive report.

---

## Repository Structure
```text
supply-chain-optimization/
├── data/
│   ├── raw/
│   │   └── supply_chain_data.csv
│   └── processed/
│       ├── cleaned_supply_chain.csv
│       ├── daily_demand_timeseries.csv
│       └── supplier_performance.csv
├── notebooks/
│   ├── 01_data_cleaning_and_eda.ipynb
│   ├── 02_demand_forecasting.ipynb
│   ├── 03_stockout_and_inventory_opt.ipynb
│   └── 04_supplier_analysis.ipynb
├── sql/
│   └── supply_chain_queries.sql
├── app.py                  # Interactive Streamlit dashboard
├── requirements.txt        # Python dependencies
└── README.md               # Project documentation
```

---

## Technology Stack
* **Programming & Data Processing:** Python 3.12, Pandas, NumPy
* **Machine Learning & Time-Series:** Scikit-learn, XGBoost, Statsmodels (ARIMA, Holt-Winters)
* **Database & Querying:** MySQL
* **Visualization & Deployment:** Streamlit, Plotly, Power BI, GitHub

---

## Key Analytical Results
* **Forecasting Performance:** ARIMA (97.23% accuracy), Holt-Winters, and XGBoost all exceeded **90% accuracy** on out-of-sample daily demand validation.
* **Stockout Classification:** Random Forest and XGBoost classifiers achieved **88.0% accuracy** (92.3% precision, 85.7% recall, 88.9% F1-score) in identifying high-risk SKUs requiring immediate replenishment.
* **Supplier Insights:** **Supplier 1** ranked #1 overall with the lowest average defect rate (**1.80%**), fastest average lead time (**14.78 days**), and highest revenue contribution (**$157,529.00**). **Supplier 3** exhibited the longest lead time (**20.13 days**), while **Supplier 4** had the highest average manufacturing cost (**$62.71**).

---

## How to Run Locally

### 1. Clone the Repository
```bash
git clone [https://github.com/your-username/supply-chain-optimization.git](https://github.com/your-username/supply-chain-optimization.git)
cd supply-chain-optimization
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Execute Jupyter Notebooks (Optional)
Run the notebooks in `notebooks/` sequentially (`01` through `04`) to regenerate processed datasets and model metrics.

### 4. Launch the Streamlit Dashboard
```bash
streamlit run app.py
```

---

## SQL & Power BI Integration
* **MySQL:** Execute `sql/supply_chain_queries.sql` after importing `data/processed/cleaned_supply_chain.csv` into `supply_chain_db` to extract high-risk SKUs, category margins, and supplier rankings.
* **Power BI:** Connect Power BI Desktop to the three CSV files inside `data/processed/`, link `cleaned_supply_chain[supplier_name]` to `supplier_performance[supplier_name]`, and explore executive sales, inventory reorder alerts, and supplier scorecards.