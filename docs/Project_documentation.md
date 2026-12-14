# Walmart Sales Analysis & Weekly Sales Prediction
## Comprehensive Project Documentation & Technical Reasoning

---

## Project Metadata & Contributors

| Item | Description |
|---|---|
| **Project Title** | Walmart Sales Analysis & Weekly Sales Prediction |
| **Program** | Digital Egypt Pioneers Initiative (DEPI) |
| **Track** | Data Science |
| **Project Type** | Graduation Capstone Project |
| **Dataset** | Walmart Sales Dataset – Kaggle |
| **Dataset Page** | Kaggle Walmart Dataset (6,435 records, 45 stores) |
| **Dataset Link** | [Walmart Sales Dataset on Kaggle](https://www.kaggle.com/datasets/yasserh/walmart-dataset) |
| **Records** | 6,435 weekly store records |
| **Stores** | 45 |
| **Time Period** | February 2010 – October 2012 |
| **Target Variable** | `Weekly_Sales` |
| **Primary Tools** | Python, Pandas, NumPy, Scikit-learn, Dash, Plotly, Matplotlib, Seaborn, MLflow, MySQL |

### Contributors
- Ahmed Abdelhay Aladdin (Team Leader)
- Mariam Ahmed Mustafa Elgohr
- Sara Metwally Farouk Ellahony
- Doaa Yaser Hesn
- Alaa Waleed Zekry Elemary
- Ganna Mohammed Ali Mousa

> **Project scope:** This document describes the work implemented in the current Walmart capstone project, including the interactive Dash dashboard (`app.py`) and MySQL schema and analytical scripts (`sql/`). It does not claim that unimplemented components such as XGBoost, FastAPI, Docker, or CI/CD are part of the delivered solution.

---

# 1. Executive Overview & Business Case

## 1.1 Business Context & Problem Statement

Retail businesses need to understand how sales change across stores and over time. Differences between store locations, holiday periods, and external economic conditions can make sales performance difficult to interpret using a single overall average.

This project uses historical Walmart weekly sales data to explore these patterns and build a Machine Learning model that estimates weekly sales.

The project focuses on four main business questions:

- **Store Performance:** How does weekly sales performance vary across Walmart stores?
- **Seasonality & Holidays:** How do weekly sales patterns change over time, and how do holiday weeks compare with regular weeks?
- **External Factors:** What relationships can be observed between weekly sales and Temperature, Fuel Price, CPI, and Unemployment?
- **Sales Prediction:** Which regression model provides the strongest predictive performance on the prepared dataset?

## 1.2 Project Objectives

The main objectives are to:

1. Understand the structure and quality of the Walmart dataset.
2. Perform data cleaning and preprocessing.
3. Explore sales distributions, store-level differences, and time-related patterns.
4. Prepare useful features for Machine Learning.
5. Train and compare multiple regression algorithms.
6. Evaluate model performance using regression metrics.
7. Use MLflow to track experiments, parameters, metrics, and trained model artifacts.

---

# 2. Dataset & Data Understanding

## 2.1 Dataset Source

The project uses the Walmart weekly sales dataset available on Kaggle.

**Dataset link:** [Walmart Sales Dataset – Kaggle](https://www.kaggle.com/datasets/yasserh/walmart-dataset)

The dataset contains 6,435 observations from 45 Walmart stores. Each record represents the weekly sales of one store, together with holiday, environmental, and economic information.

- **Number of records:** 6,435
- **Number of stores:** 45
- **Weekly observations per store:** 143
- **Date range:** February 2010 – October 2012
- **Target column:** `Weekly_Sales`

## 2.2 Dataset Features

| Feature | Description |
|---|---|
| `Store` | Store identifier |
| `Date` | Week/date of the recorded sales |
| `Weekly_Sales` | Weekly sales amount; prediction target |
| `Holiday_Flag` | Indicates whether the week is a holiday week |
| `Temperature` | Temperature in the store's region |
| `Fuel_Price` | Regional fuel price |
| `CPI` | Consumer Price Index |
| `Unemployment` | Regional unemployment rate |

## 2.3 Business Meaning of the Target

The target variable is `Weekly_Sales`.

The regression task is to estimate the weekly sales value based on store information, holiday status, and the available environmental and economic features.

---

# 3. Data Preparation & Feature Engineering

## 3.1 Data Inspection

The dataset was inspected to understand its dimensions, column names, data types, and basic statistical properties.

The inspection process included:

- Reviewing the first and last records.
- Checking data types.
- Reviewing descriptive statistics.
- Checking missing values.
- Checking duplicate records.
- Reviewing the distribution of the target variable.

## 3.2 Data Cleaning

The preparation stage focused on ensuring that the dataset was suitable for analysis and model training.

The checks included:

- Identifying missing values.
- Checking and removing duplicate records where applicable.
- Preparing date-related information for analysis.
- Reviewing numerical columns and their value ranges.

**Dataset size after the documented cleaning stage:** 6,435 records and 34 columns in the prepared project dataset (`data/cleaned_walmart_sales.csv`), after feature preparation and verification of duplicate records as recorded in the project workflow.

> The original Kaggle dataset contains 8 columns. The larger prepared feature set includes additional columns created during preprocessing and feature engineering.

## 3.3 Feature Engineering

Time-related features were extracted from the `Date` column to help the models represent calendar patterns.

The project uses:

- `Year`
- `Month`
- `Week`

These features provide additional information about when each weekly sales observation occurred.

## 3.4 Categorical Encoding

The `Store` column represents store identifiers rather than continuous numerical measurements.

To prepare it for regression models, One-Hot Encoding was applied using:

```python
X = pd.get_dummies(X, columns=['Store'], dtype=int)
```

This converts the store identifier into separate binary columns.

## 3.5 Feature Selection

The model input features used in the documented training workflow were:

```python
features = [
    'Store',
    'Holiday_Flag',
    'Temperature',
    'Fuel_Price',
    'CPI',
    'Unemployment',
    'Month',
    'Week'
]
```

The target variable was:

```python
y = df['Weekly_Sales']
```

After encoding `Store`, the resulting feature matrix was used for model training.

## 3.6 Train-Test Split

The dataset was divided into training and testing subsets using an 80/20 split.

```python
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)
```

- **Training set:** 80% of the data.
- **Testing set:** 20% of the data.
- **Random state:** 42, to make the split reproducible.

---

# 4. Exploratory Data Analysis (EDA)

Exploratory Data Analysis was used to understand the dataset before building the predictive models.

## 4.1 Sales Distribution

The `Weekly_Sales` variable was examined to understand its distribution, central tendency, spread, and unusual values.

This step helps identify the level of variation in weekly sales and provides context for interpreting model errors.

## 4.2 Store-Level Sales Analysis

Weekly sales were compared across stores to identify differences in performance.

Store-level analysis is important because an overall sales average may hide differences between individual locations.

## 4.3 Time-Based Sales Analysis

The date-related features were used to explore sales patterns across different time periods.

The analysis considered weekly and monthly patterns to understand how sales vary over time.

## 4.4 Holiday Analysis

The `Holiday_Flag` feature was examined to compare sales during holiday weeks with sales during non-holiday weeks.

This analysis helps investigate whether holiday periods are associated with changes in weekly sales.

## 4.5 Economic & Environmental Factors

The following variables were explored in relation to `Weekly_Sales`:

- Temperature
- Fuel Price
- CPI
- Unemployment

The purpose was to understand whether these external variables show observable relationships with weekly sales.

> Correlation or visual association does not prove that a variable causes sales to increase or decrease.

---

# 5. Machine Learning Modeling

## 5.1 Modeling Objective

The Machine Learning task is a **Regression Problem** because the target variable, `Weekly_Sales`, is a continuous numerical value.

The project implemented and compared three regression algorithms:

1. Linear Regression
2. Decision Tree Regressor
3. Random Forest Regressor

## 5.2 Linear Regression

Linear Regression was used as a baseline model.

It estimates the relationship between the input features and weekly sales using a linear function.

The `fit_intercept` parameter was tested with different configurations:

- `fit_intercept=True`
- `fit_intercept=False`

## 5.3 Decision Tree Regressor

Decision Tree Regressor was used to model non-linear relationships between the input features and weekly sales.

Different values of `max_depth` were tested:

- 5
- 10
- 15
- 20
- `None`

The `random_state` parameter was set to 42 for reproducibility.

## 5.4 Random Forest Regressor

Random Forest Regressor combines multiple decision trees and averages their predictions.

Different values of `n_estimators` were evaluated:

- 50
- 100
- 150
- 200

The `random_state` parameter was set to 42.

Random Forest achieved the strongest performance among the three model families in the recorded comparison.

---

# 6. Model Evaluation & Performance Comparison

## 6.1 Evaluation Metrics

The models were evaluated using regression metrics.

### R² Score

Measures how much of the variation in the target variable is explained by the model.

A value closer to 1 generally indicates a better fit.

### Root Mean Squared Error (RMSE)

Measures the typical prediction error while giving larger errors more weight.

Lower RMSE indicates better performance.

### Mean Absolute Error (MAE)

Measures the average absolute difference between actual and predicted sales.

Lower MAE indicates better performance.

### Mean Absolute Percentage Error (MAPE)

Measures prediction error as a percentage of actual values. It can be difficult to interpret when actual target values are zero or very close to zero.

## 6.2 Recorded Model Comparison

The following table summarizes the best recorded configuration for each model family in the project comparison.

| Model | Best Recorded Configuration | RMSE | R² | MAE |
|---|---|---:|---:|---:|
| Random Forest | `n_estimators=50` | **140,645.14** | **0.939** | **72,860.83** |
| Linear Regression | `fit_intercept=True` | 155,583.14 | 0.925 | 93,790.92 |
| Decision Tree | `max_depth=None` | 186,656.17 | 0.892 | 94,739.31 |

## 6.3 Best Model Selection

**Selected Model: Random Forest Regressor**

Random Forest was selected because it achieved the lowest recorded RMSE and MAE, along with the highest recorded R² score among the evaluated models.

Its selected configuration was:

```python
RandomForestRegressor(
    n_estimators=50,
    random_state=42
)
```

### Best Recorded Results

- **R² Score:** 0.939
- **RMSE:** 140,645.14
- **MAE:** 72,860.83

These values describe the recorded MLflow best-RMSE run (`n_estimators=50`). The exported `models/best_model.pkl` used by the Dash app was saved from the notebook comparison run (`n_estimators=200`, `random_state=42`), which achieves test R² 0.9378, RMSE 141,785.62, and MAE 72,624.21. Both sets of results should be regenerated if the training split or preprocessing changes.

---

# 7. MLOps & Experiment Tracking with MLflow

## 7.1 Why MLflow?

MLflow was integrated to organize Machine Learning experiments and make model comparisons easier.

Instead of keeping model parameters and evaluation results separately, MLflow provides a central interface for recording experiments.

## 7.2 Experiment Tracking

The project created an MLflow experiment named:

**Walmart Sales Prediction**

The experiments tracked different model configurations, including:

- Linear Regression with different `fit_intercept` values.
- Random Forest with different `n_estimators` values.
- Decision Tree with different `max_depth` values.

## 7.3 Parameters Logging

Model parameters were recorded to identify the configuration used in each run.

Examples include:

- Model name.
- `n_estimators`.
- `max_depth`.
- `fit_intercept`.
- `random_state`.

## 7.4 Metrics Logging

The following evaluation metrics were logged:

- RMSE
- MAE
- R²

This makes it possible to compare model performance across experiment runs.

## 7.5 Model Artifact Logging

Trained models were saved as MLflow artifacts using the Scikit-learn integration.

Example:

```python
mlflow.sklearn.log_model(
    sk_model=final_model,
    name="random_forest_model",
    serialization_format="pickle"
)
```

The saved model artifact allows the trained model to be stored with its experiment run.

**Note:** Pickle-based model files should only be loaded from trusted sources.

## 7.6 MLflow Tracking Storage

The local MLflow setup uses:

- `mlflow.db` for experiment metadata and run information.
- `mlruns/` for stored run artifacts.

The MLflow UI can be launched using:

```bash
mlflow ui --backend-store-uri "sqlite:///mlflow.db" --port 5052
```

Then open:

[http://127.0.0.1:5052](http://127.0.0.1:5052)

The exact path should be adjusted if the project folder is located elsewhere.

---

# 8. Project Workflow

The implemented workflow can be summarized as follows:

```text
Walmart Dataset (Kaggle)
          |
          v
Data Loading & Inspection
          |
          v
Data Cleaning
          |
          v
Feature Engineering
          |
          v
Exploratory Data Analysis
          |
          v
Train-Test Split
          |
          v
Machine Learning Modeling
          |
          +---------------------+
          |          |          |
          v          v          v
      Linear     Decision    Random
     Regression    Tree      Forest
          |          |          |
          +----------+----------+
                     |
                     v
             Model Evaluation
                     |
                     v
              Model Comparison
                     |
                     v
           Best Model Selection
                     |
                     v
          MLflow Experiment Tracking
                     |
                     v
            Model Artifact Logging
```

---

# 9. Business Value & Practical Applications

The project demonstrates how historical sales data can be used to support retail analysis and predictive modeling.

Potential applications include:

- **Sales Planning:** Using predicted weekly sales as an additional input when preparing sales plans.
- **Store Performance Monitoring:** Comparing stores and identifying differences in sales performance.
- **Seasonal Planning:** Reviewing historical sales behavior around holiday periods.
- **Data-Driven Decisions:** Using analysis and model outputs to support business discussions.

These are potential applications of the analysis. The project does not currently implement an automated inventory optimization or real-time decision system.

---

# 10. Limitations & Future Improvements

## 10.1 Current Limitations

- The dataset covers a historical period from 2010 to 2012.
- The available features do not include product-level sales, inventory levels, customer transactions, or profit margins.
- A random train-test split does not fully represent a future-time forecasting scenario.
- Model performance may change when evaluated on a chronological holdout period.
- The current project does not include a standalone REST prediction API or containerized cloud deployment.

## 10.2 Future Improvements

Possible extensions include:

1. Use a chronological train-test split to evaluate forecasting on later weeks.
2. Test additional regression algorithms such as Gradient Boosting or XGBoost.
3. Apply systematic hyperparameter tuning.
4. Add model interpretability using feature importance or SHAP.
5. Extend the existing Dash dashboard (`app.py`) with scenario comparison and export tools.
6. Develop a standalone prediction API and containerize the deployment.
7. Add automated model validation and monitoring.

These are proposed improvements, not components claimed as completed deliverables.

---

# 11. Conclusion

This project applies a complete introductory Data Science and Machine Learning workflow to Walmart's historical weekly sales data.

It covers data understanding, cleaning, feature engineering, exploratory analysis, regression modeling, model evaluation, and experiment tracking with MLflow.

Three regression algorithms were implemented and compared. Based on the recorded results, Random Forest Regressor achieved the strongest performance, with an R² score of 0.939, an RMSE of 140,645.14, and an MAE of 72,860.83.

MLflow was also integrated to track experiment parameters and metrics and to save trained model artifacts.

Overall, the project demonstrates how Python-based analytics and Machine Learning can be combined to explore retail sales patterns, compare predictive models, and create a reproducible model development workflow.

---

## References

- **Dataset:** [Walmart Sales Dataset – Kaggle](https://www.kaggle.com/datasets/yasserh/walmart-dataset)
- **Pandas Documentation:** https://pandas.pydata.org/docs/
- **Scikit-learn Documentation:** https://scikit-learn.org/stable/
- **MLflow Documentation:** https://mlflow.org/docs/latest/

## Project Deliverables

- Walmart sales analysis and preprocessing notebook.
- Exploratory Data Analysis and visualizations.
- Linear Regression model.
- Decision Tree Regressor model.
- Random Forest Regressor model.
- Model evaluation and comparison.
- MLflow experiment tracking.
- Saved trained model artifacts.
