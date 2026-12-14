# 📑 Technical Report: Walmart Sales Analysis & Weekly Sales Prediction
**Data Science, Modeling, and Experiment Tracking Specifications**

---

## 1. Mathematical Formulations & Algorithms

### 1.1 Regression Problem Formulation
The project aims to predict Walmart's weekly sales using historical store, holiday, environmental, and economic information.

The target variable is defined as:
$$y = \text{Weekly\_Sales}$$

The regression models estimate weekly sales as:
$$\hat{y}_i = f(X_i)$$

Where:
* $y_i$: Actual weekly sales.
* $\hat{y}_i$: Predicted weekly sales.
* $X_i$: Input feature vector.
* $f$: The trained regression model.

Three regression algorithms were implemented and evaluated:

1. **Linear Regression:** Estimates the relationship between input features and weekly sales using a linear equation:
   $$\hat{y} = \beta_0 + \beta_1x_1 + \cdots + \beta_px_p$$

2. **Decision Tree Regressor:** Uses a sequence of decision rules to partition the feature space into distinct regions and predicts a numerical value for each region.

3. **Random Forest Regressor:** An ensemble method that combines predictions from multiple decision trees to improve accuracy and control overfitting:
   $$\hat{y} = \frac{1}{K}\sum_{k=1}^{K} f_k(X)$$
   *(Where $K$ represents the total number of trees in the forest).*

---

### 1.2 Evaluation Metrics
The models were evaluated using the following standard regression metrics:

* **Coefficient of Determination ($R^2$):**
  $$R^2 = 1 - \frac{\sum_{i=1}^{n}(y_i - \hat{y}_i)^2}{\sum_{i=1}^{n}(y_i - \bar{y})^2}$$

* **Root Mean Squared Error ($\text{RMSE}$):**
  $$\text{RMSE} = \sqrt{\frac{1}{n}\sum_{i=1}^{n}(y_i - \hat{y}_i)^2}$$

* **Mean Absolute Error ($\text{MAE}$):**
  $$\text{MAE} = \frac{1}{n}\sum_{i=1}^{n}|y_i - \hat{y}_i|$$

* **Mean Absolute Percentage Error ($\text{MAPE}$):**
  $$\text{MAPE} = \frac{100}{n}\sum_{i=1}^{n} \left|\frac{y_i - \hat{y}_i}{y_i}\right|$$

> **Interpretation:** Lower $\text{RMSE}$ and $\text{MAE}$ values indicate smaller prediction errors, while a higher $R^2$ score indicates a better fit to the variance in the data.

---

## 2. Experimental Benchmark Results

The following table presents the recorded results of the best configurations tested for each implemented model:

| Model Identifier | Best Configuration | Test RMSE ($) | Test $R^2$ | Test MAE ($) |
| :--- | :--- | :---: | :---: | :---: |
| `LinearRegression` | `fit_intercept=True` | $155,583.14 | 0.925 | $93,790.92 |
| `DecisionTreeRegressor` | `max_depth=None` | $186,656.17 | 0.892 | $94,739.31 |
| 🏆 **`RandomForestRegressor`** | **`n_estimators=50`** | **$140,645.14** | **0.939** | **$72,860.83** |

### 🌟 Selected Model: Random Forest Regressor
Random Forest achieved the strongest recorded performance among the three implemented algorithms:
* **$R^2$ Score:** `0.939`
* **RMSE:** `$140,645.14`
* **MAE:** `$72,860.83`

These results indicate that the selected model explains approximately **93.9%** of the variance in the evaluated target data.

> **Note:** The table above reflects the best MLflow run (`n_estimators=50`). The serialized `models/best_model.pkl` served in `app.py` was exported from the notebook comparison run (`n_estimators=200`, `random_state=42`), achieving test $R^2 = 0.9378$, $\text{RMSE} = \$141,785.62$, and $\text{MAE} = \$72,624.21$. Cross-validation results are not included because a verified 5-fold cross-validation benchmark was not part of the documented experiments.

---

## 3. Hyperparameter Configuration

The following configurations and search spaces were tested during model development:

### 3.1 Linear Regression
```python
LinearRegression(
    fit_intercept=True
)
```
* **Evaluated values:** `fit_intercept=[True, False]`

### 3.2 Decision Tree Regressor
```python
DecisionTreeRegressor(
    max_depth=None,
    random_state=42
)
```
* **Tested `max_depth` values:** `[5, 10, 15, 20, None]`

### 3.3 Random Forest Regressor — Selected Model
```python
RandomForestRegressor(
    n_estimators=50,
    random_state=42
)
```
* **Tested `n_estimators` values:** `[50, 100, 150, 200]`
* **Reproducibility:** Both the `n_estimators=50` MLflow run and the `n_estimators=200` notebook export (`models/best_model.pkl`) use a fixed `random_state=42` to guarantee reproducible results.

---

## 4. Software Architecture & Experiment Tracking Specifications

| Component | Technology / Implementation |
| :--- | :--- |
| **Programming Language** | Python 3.12+ |
| **Data Manipulation** | Pandas, NumPy |
| **Machine Learning** | Scikit-learn |
| **Data Visualization** | Matplotlib, Seaborn, Plotly |
| **Interactive Dashboard** | Dash, Dash Bootstrap Components (`app.py`) |
| **Relational Database** | MySQL (`sql/`) |
| **Experiment Tracking** | MLflow 3.18.0 |
| **Metadata Storage** | SQLite |
| **Model Artifact Storage** | Local MLflow `mlruns` directory |
| **Development Environment** | Jupyter Notebook |
| **Model Serialization** | Pickle (via MLflow Scikit-learn integration) |

---

### 4.1 MLflow Experiment Tracking
**MLflow** was integrated to manage, log, and compare Machine Learning experiments under the experiment name:
> **`Walmart Sales Prediction`**

The tracking implementation includes:
* **Parameter Logging:** Recording model configurations such as `n_estimators`, `max_depth`, and `fit_intercept`.
* **Metric Logging:** Recording evaluation metrics ($\text{RMSE}$, $\text{MAE}$, and $R^2$).
* **Experiment Comparison:** Side-by-side comparison of different algorithms and hyperparameter configurations.
* **Model Logging:** Saving trained Scikit-learn models as versioned MLflow artifacts.
* **Run Management:** Organizing all model runs systematically under the `Walmart Sales Prediction` experiment.

### 4.2 Tracking Storage Structure
The local MLflow setup relies on the following storage architecture:
* `mlflow.db`: SQLite database storing experiment and run metadata, parameters, and metrics.
* `mlruns/`: Local directory storing serialized model artifacts and associated run files.

The **MLflow UI** provides an interactive web interface to inspect experiments, compare metrics visually, and retrieve logged model artifacts.

### 4.3 Current Implementation Scope & Future Extensions
The completed implementation covers data preparation, exploratory data analysis, MySQL schema and analytical views (`sql/`), regression modeling, model evaluation, local MLflow experiment tracking, and an interactive five-page Dash dashboard (`app.py`).

The following production and deployment technologies are **not** part of the currently implemented scope and represent planned future extensions:
* **API Serving:** FastAPI
* **Containerization:** Docker
* **Automation:** GitHub Actions CI/CD
* **Deployment:** Automated cloud/production deployment