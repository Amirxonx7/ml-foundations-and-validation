<div align="center">

# 📊 ML Foundations, Pipelines & Validation Toolkit
### *Machine Learning asoslari, Pipeline'lar, Validatsiya va Optuna optimizatsiyasi*

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Optuna](https://img.shields.io/badge/Optuna-1E3A8A?style=for-the-badge&logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-F37626?style=for-the-badge&logo=jupyter&logoColor=white)

</div>

---

## 📌 Overview · Loyiha haqida

**🇬🇧 English:**  
A comprehensive, progressive **Machine Learning & Model Validation** collection spanning fundamentals, `scikit-learn` custom pipelines & ensembles, analytical linear regression, and **from-scratch cross-validation splitters paired with Optuna hyperparameter optimization**. Includes Uzbek-annotated study notebooks for the local ML community.

**🇺🇿 O'zbekcha:**  
Machine Learning asoslaridan tortib murakkab `Pipeline`, ansambllar, **noldan yozilgan kross-validatsiya funksiyalari (`KFold`, `GroupKFold`, `StratifiedKFold`, `TimeSeriesSplit`)** va **Optuna** yordamida giperparametrlarni sozlashgacha bo'lgan to'liq amaliy to'plam.

---

## 🗂️ Repository Modules · Bo'limlar

### 1. [`01-ml-foundations-uz/`](01-ml-foundations-uz/) *(O'zbek tilidagi ML asoslari)*
- `00_binary_classifier_logreg.ipynb` — Logistic Regression & feature engineering
- `01_binary_classifier_svm_tree.ipynb` — Decision boundaries: Logistic Regression vs. SVM vs. Decision Tree
- `02_multiclassi_one-hot.ipynb` — Multi-class classification, One-Hot Encoding & Random Forest
- `03_split_crossval.ipynb` — Overfitting analysis, Train/Test Split & Cross-Validation
- `04_regression.ipynb` — Linear Regression modeling & evaluation
- `05_clustering.ipynb` — K-Means clustering fundamentals

### 2. [`02-ml-advanced-pipelines/`](02-ml-advanced-pipelines/)
- `regularization.ipynb` — L1/L2 regularization & Logistic Regression CV
- `gridsearch.ipynb` — Systematic hyperparameter search (`GridSearchCV` on SVM & Trees)
- `metrics.ipynb` — Precision, Recall, ROC-AUC & threshold analysis
- `ensembles.ipynb` — Bagging, Boosting, Stacking & Voting classifiers
- `pipelines.ipynb` — Custom `BaseEstimator` / `TransformerMixin` classes inside `sklearn.pipeline.Pipeline`

### 3. [`03-validation-and-optuna/`](03-validation-and-optuna/validation_pipeline.py)
- **From-scratch splitters:** `random_split`, `random_split_3`, `date_split`, `date_split_3`, `kfold_indices`, `group_kfold_indices` (greedy balanced grouping), `stratified_kfold_indices`, `time_series_indices` (expanding window)
- **Feature engineering & modeling:** `Lasso`, `ElasticNet`, `StandardScaler`, `permutation_importance`, and **Optuna** hyperparameter optimization on RentHop listings

### 4. [`04-linear-regression-theory/`](04-linear-regression-theory/linear_regression.ipynb)
- Vector-form normal equation derivation $(X^TX)^{-1}X^Ty$, L1/L2 geometric sparsity intuition, polynomial basis expansion, and `LinearRegression` / `Ridge` / `Lasso` / `ElasticNet` implementation.

---

## ⚙️ Quick Start

```bash
pip install -r requirements.txt
```

---

<p align="center">
  Author: <b>Abdumannonov Amirxon</b> (<a href="https://github.com/Amirxonx7">@Amirxonx7</a> · Telegram: <a href="https://t.me/robettal">@robettal</a>)
</p>
