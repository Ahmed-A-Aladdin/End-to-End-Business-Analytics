# Walmart Sales Intelligence Dashboard

An end-to-end business analytics and machine learning project built for the Digital Egypt Pioneers Initiative (DEPI 2026). It combines exploratory data analysis, a relational star-schema design, MLflow-tracked regression modeling, and a five-page interactive Dash application for exploring Walmart store performance and forecasting weekly sales.

## Project structure

```text
.
├── app.py                  # Multi-page Dash web application
├── analytics.py            # Startup data validation, filtering, and Plotly chart builders
├── ml/
│   └── predictor.py        # Model loading, input validation, and live inference
├── models/
│   ├── best_model.pkl      # Trained Random Forest regressor (tracked via Git LFS)
│   └── model_columns.pkl   # Feature schema expected by the model
├── data/
│   ├── Walmart_Sales.csv           # Raw dataset (6,435 store-weeks, 45 stores)
│   └── cleaned_walmart_sales.csv   # Prepared dataset used in notebook & ML evaluation
├── notebooks/
│   └── Walmart Sales.ipynb # EDA, outlier analysis, MLflow experiments, model selection
├── sql/
│   ├── 1_create_tables.sql # MySQL star-schema DDL (stores, weeks, weekly_sales)
│   └── 2_load_and_query.sql # Date normalization, ETL load, views, and checks
├── assets/
│   ├── style.css           # Dashboard styling
│   └── walmart_logo.png    # Brand mark
├── docs/
│   ├── database_design.png                         # Star-schema ERD
│   ├── Executive_Summary.md                        # High-level summary and outcomes
│   ├── Technical_Report.md                         # Mathematical formulation & MLflow specs
│   ├── Project_documentation.md                    # Full technical documentation
│   ├── Project_Proposal.pdf                        # Original DEPI project proposal
│   ├── Walmart_Sales_Intelligence_Presentation.pdf # Project slide deck (PDF)
│   ├── Walmart_Sales_Intelligence_Presentation.pptx # Editable PowerPoint deck
│   └── project_overview_infographic.jpg            # End-to-end architecture overview
└── requirements.txt
```

## Dashboard pages

- **Executive overview:** KPI cards, weekly sales trend with a four-week rolling average, store contribution ranking, holiday lift comparison, sales histogram, and monthly totals grouped by year.
- **Store performance:** top and bottom ten stores ranked by average weekly sales, full store comparison, weekly trends for the eight highest-volume selected stores, and store-level distributions.
- **Holiday analysis:** holiday vs. non-holiday average comparison, sales distributions, per-store averages, and a weekly timeline highlighting holiday-flagged weeks.
- **Economic factors:** scatter plots with OLS trendlines for temperature, fuel price, CPI, and unemployment, plus a Pearson correlation matrix (these show associations, not causal effects).
- **Sales prediction:** model evaluation summary (test R², MAE, RMSE, and 100% - MAPE accuracy), actual-vs-predicted scatter plot, and an interactive predictor for `Weekly_Sales`.

Store selection, reporting period, and week classification are shared global filters across the four analytics pages. Empty filter combinations are handled explicitly.

## Machine learning pipeline

Three regression models were trained on an 80/20 split (5,148 training rows, 1,287 test rows, `random_state=42`) using 52 features (`Holiday_Flag`, `Temperature`, `Fuel_Price`, `CPI`, `Unemployment`, `Month`, `Week`, plus one-hot encoded `Store_1` through `Store_45`) and tracked with MLflow:

| Model | Train R² | Test R² | MAE | RMSE | Accuracy (100% - MAPE) |
| --- | ---: | ---: | ---: | ---: | ---: |
| **Random Forest (`n_estimators=200`)** | **0.992** | **0.938** | **\$72,624** | **\$141,786** | **93.45%** |
| Linear Regression | 0.924 | 0.925 | \$93,791 | \$155,583 | 90.59% |
| Decision Tree | 1.000 | 0.892 | \$94,739 | \$186,656 | 91.33% |

Random Forest was selected as the production model for achieving the lowest test RMSE and highest R². In addition to the exported `n_estimators=200` model in `models/best_model.pkl`, MLflow experiment tracking also recorded a `n_estimators=50` run (`R² = 0.939`, `RMSE = $140,645`, `MAE = $72,861`).

## Database (SQL)

The relational warehouse schema in `sql/` implements the three-table star design (`stores`, `weeks`, and `weekly_sales`) plus `v_sales_details`, `v_store_summary`, and `v_monthly_sales` views:

- [1_create_tables.sql](sql/1_create_tables.sql): creates the `walmart_db` database, staging table, normalized dimension/fact tables, and foreign keys.
- [2_load_and_query.sql](sql/2_load_and_query.sql): normalizes `DD-MM-YYYY` and `YYYY-MM-DD` date formats (fixing swapped day/month entries), populates the tables, creates analytical views, and runs summary checks.

![Database Design ERD](docs/database_design.png)

## Documentation & Reports

- [Executive Summary](docs/Executive_Summary.md)
- [Technical Report](docs/Technical_Report.md)
- [Comprehensive Project Documentation](docs/Project_documentation.md)
- [Project Proposal (PDF)](docs/Project_Proposal.pdf)
- [Project Presentation (PDF)](docs/Walmart_Sales_Intelligence_Presentation.pdf)
- [Project Presentation (PowerPoint)](docs/Walmart_Sales_Intelligence_Presentation.pptx)
- [Project Overview Infographic](docs/project_overview_infographic.jpg)

## Run locally

`models/best_model.pkl` is stored with Git LFS. Ensure Git LFS is installed before cloning or pulling:

```bash
git lfs install
git clone <repo-url>
cd End-to-End-Business-Analytics
git lfs pull

python -m pip install -r requirements.txt
python app.py
```

Open `http://127.0.0.1:8050` in your browser. Run `python app.py` from the repository root (`analytics.py` and `ml/predictor.py` resolve data and model paths relative to the project directory).

## KPI calculations

- **Total sales:** sum of `Weekly_Sales` for the current filtered store-week rows.
- **Average weekly sales / store:** arithmetic mean of `Weekly_Sales` across those store-week observations.
- **Highest weekly sales:** maximum single-row `Weekly_Sales` value in the current selection.
- **Stores included:** distinct `Store` values represented in the current filtered rows.
- **Trend:** sum of weekly sales grouped by `Date` across selected stores.
- **Holiday comparison:** mean `Weekly_Sales` for `Holiday_Flag=1` against `Holiday_Flag=0`.

## Data checks & notes

- At startup, `analytics.py` checks required columns, missing values, numeric types, supported holiday flags (`0` or `1`), and duplicate `(Store, Date)` records. Dates in `data/Walmart_Sales.csv` are parsed with `dayfirst=True` and sorted chronologically.
- The dataset contains 6,435 rows across 45 stores with no missing values and no duplicate store/date pairs. It only provides a binary `Holiday_Flag` and does not name individual holidays.
- `data/cleaned_walmart_sales.csv` preserves the original date parsing from the modeling phase (where day and month were swapped on certain rows, as documented in the presentation) so that the bundled `models/best_model.pkl` reproduces the exact reported evaluation metrics.

## Team

- Ahmed Abdelhay Aladdin (Team Leader)
- Mariam Ahmed Mustafa Elgohr
- Sara Metwally Farouk Ellahony
- Doaa Yaser Hesn
- Alaa Waleed Zekry Elemary
- Ganna Mohammed Ali Mousa
