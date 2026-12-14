# 🛒 Walmart Business Analytics & Sales Prediction Platform

![Python](https://img.shields.io/badge/Python-3.8%2B-blue?style=for-the-badge&logo=python)
![Machine Learning](https://img.shields.io/badge/Machine%20Learning-Scikit--Learn-orange?style=for-the-badge&logo=scikit-learn)
![MLflow](https://img.shields.io/badge/MLOps-MLflow-0194E2?style=for-the-badge&logo=mlflow)
![Status](https://img.shields.io/badge/Status-Completed-success?style=for-the-badge)

---

## 📋 Executive Summary

A data-driven Machine Learning project designed to analyze Walmart's historical sales performance and predict weekly sales across **45 stores**, utilizing **6,435 weekly records**. 

This project combines **Business Analytics**, **Exploratory Data Analysis (EDA)**, **Machine Learning**, and **MLflow Experiment Tracking** to support strategic, data-driven retail decisions.

---

## 📊 1. Business Intelligence & Sales Analysis

* **Dataset Scale:** Analyzed `6,435` historical weekly sales records covering `45` Walmart stores.
* **Store Performance:** Evaluated and benchmarked sales performance across different store branches.
* **Sales Trends:** Explored weekly and seasonal fluctuations to uncover recurring demand patterns.
* **Holiday Impact:** Investigated the correlation between major holiday periods and spikes in weekly sales.
* **Economic Indicators:** Examined how external macroeconomic factors—including **Temperature**, **Fuel Price**, **Consumer Price Index (CPI)**, and **Unemployment Rate**—affect consumer spending.

---

## 🤖 2. Machine Learning & Predictive Modeling

Developed, trained, and benchmarked three regression algorithms to accurately forecast **Weekly Sales**:

### 📈 Model Performance Comparison

| Model | $R^2$ Score | RMSE | MAE |
| :--- | :---: | :---: | :---: |
| 🏆 **Random Forest Regressor** | **0.939** | **140,645** | **72,861** |
| Linear Regression | 0.925 | 155,583 | 93,791 |
| Decision Tree Regressor | 0.892 | 186,656 | 94,739 |

### 🌟 Best Performing Model: Random Forest Regressor
> **Random Forest** achieved the highest predictive accuracy and lowest error metrics among all evaluated models.

* **$R^2$ Score:** `93.9%`
* **RMSE:** `140,645.14`
* **MAE:** `72,860.83`
* **Hyperparameters:** `n_estimators = 50`, `random_state = 42` (best MLflow run; the exported `models/best_model.pkl` served by the dashboard uses `n_estimators = 200` with `R^2 = 0.938`, `RMSE = 141,785.62`, and `MAE = 72,624.21`)

---

## ⚙️ 3. MLOps & Experiment Tracking

Integrated **MLflow** to streamline, organize, and manage the end-to-end Machine Learning lifecycle:

* **Experiment Tracking:** Systematically recorded multiple model runs and experimental setups.
* **Parameter Logging:** Tracked and stored hyperparameters for reproducibility.
* **Metric Tracking:** Monitored key evaluation metrics ($R^2$, RMSE, and MAE) across runs.
* **Model Registry & Artifacts:** Saved and versioned trained models as reusable MLflow artifacts.
* **Model Comparison:** Visually compared algorithms and hyperparameter configurations to select the optimal model.

---

## 📦 4. Project Deliverables

* [x] **Cleaned & Preprocessed Dataset** ready for analysis and modeling.
* [x] **Comprehensive Exploratory Data Analysis (EDA)** with actionable insights.
* [x] **Feature Engineering** pipeline tailored for retail time-series and economic data.
* [x] **Three Trained Regression Models** (Random Forest, Linear Regression, Decision Tree).
* [x] **Model Evaluation & Benchmarking Report**.
* [x] **MLflow Experiment Tracking** setup and logs.
* [x] **Production-Ready Final Model Artifact** (Random Forest Regressor).
* [x] **Interactive 5-Page Dash Dashboard** (`app.py`) with live sales forecasting.
* [x] **MySQL Relational Schema & Analytical Views** (`sql/`).

---

## 💡 5. Business Value & Final Outcome

* **Business Value:** Provides a practical, scalable foundation for understanding Walmart's sales dynamics and forecasting future demand. These insights empower stakeholders to optimize store performance evaluations, inventory planning, and resource allocation.
* **Final Outcome:** A complete, end-to-end Data Science & MLOps workflow covering data preparation, business intelligence, predictive modeling, model evaluation, and experiment tracking.