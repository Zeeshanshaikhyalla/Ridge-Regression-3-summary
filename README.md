# Linear Regression, Evaluation Metrics & Regularization

A structured study guide and assignment repository covering goodness-of-fit metrics, regression error evaluation, and L1/L2 regularization techniques (Lasso & Ridge).

---

## Table of Contents

- [1. Goodness-of-Fit Metrics](#1-goodness-of-fit-metrics)
- [2. Regression Error Metrics](#2-regression-error-metrics)
- [3. Regularization: Ridge (L2) vs. Lasso (L1)](#3-regularization-ridge-l2-vs-lasso-l1)
- [4. Deep Dive: Ridge Regression](#4-deep-dive-ridge-regression)
- [5. Practical Guidelines & Comparisons](#5-practical-guidelines--comparisons)

---

## 1. Goodness-of-Fit Metrics

### R-Squared ($R^2$)
- **Definition:** Also known as the **coefficient of determination**, $R^2$ measures the proportion of total variance in the target variable ($y$) explained by the independent variables ($X$).
- **Formula:**
  $$R^2 = 1 - \frac{SSR}{SST} = 1 - \frac{\sum_{i=1}^{n} (y_i - \hat{y}_i)^2}{\sum_{i=1}^{n} (y_i - \bar{y})^2}$$
- **Range & Behavior:** Typically ranges from $0$ to $1$ (can be negative on non-linear models or models without an intercept if worse than predicting the mean $\bar{y}$). Never decreases when adding new features, even if they are pure noise.

### Adjusted R-Squared ($\bar{R}^2$)
- **Definition:** Modifies $R^2$ to penalize the inclusion of unnecessary predictors relative to sample size ($n$) and predictor count ($p$).
- **Formula:**
  $$\bar{R}^2 = 1 - \left[ \frac{(1 - R^2)(n - 1)}{n - p - 1} \right]$$
- **When to Use:** Comparing regression models with different numbers of features, performing feature selection, or working with high-dimensional / small-sample datasets.

---

## 2. Regression Error Metrics

All three metrics evaluate prediction error across $n$ observations (lower values indicate better performance):

| Metric | Formula | Units | Advantages | Disadvantages |
| :--- | :--- | :--- | :--- | :--- |
| **MAE** | $\frac{1}{n} \sum_{i=1}^{n} \lvert y_i - \hat{y}_i \rvert$ | Same as $y$ | Intuitive average error; robust to outliers | Not differentiable at $0$; under-penalizes large misses |
| **MSE** | $\frac{1}{n} \sum_{i=1}^{n} (y_i - \hat{y}_i)^2$ | Squared units of $y$ | Smooth and differentiable everywhere; penalizes large errors | Squared units are less intuitive; sensitive to outliers |
| **RMSE** | $\sqrt{\frac{1}{n} \sum_{i=1}^{n} (y_i - \hat{y}_i)^2}$ | Same as $y$ | Same units as target; strongly penalizes large errors | Sensitive to outliers; always $\ge \text{MAE}$ |

---

## 3. Regularization: Ridge (L2) vs. Lasso (L1)

Regularization prevents overfitting by adding a penalty controlled by hyperparameter $\lambda$ (or $\alpha$) to the loss function, shrinking large weights and reducing model variance.

| Aspect | Ridge Regression (L2) | Lasso Regression (L1) |
| :--- | :--- | :--- |
| **Penalty Term** | $\lambda \sum_{j=1}^{p} \beta_j^2$ | $\lambda \sum_{j=1}^{p} \lvert \beta_j \rvert$ |
| **Coefficient Shrinkage** | Shrinks weights smoothly toward $0$ (never exact $0$) | Can shrink unimportant weights to **exact $0$** |
| **Feature Selection** | No (keeps all features in a dense model) | **Yes** (produces sparse models automatically) |
| **Correlated Features** | Distributes weights roughly evenly across correlated predictors | Arbitrarily keeps one predictor and zeroes out others |
| **Best Use Case** | Many independent variables that are all potentially relevant or collinear | High-dimensional data where only a small subset of features truly matters |

---

## 4. Deep Dive: Ridge Regression

### OLS vs. Ridge
- **OLS:** Minimizes $\text{RSS}$ with closed-form $\hat{\beta}_{\text{OLS}} = (X^T X)^{-1} X^T y$. Unbiased, but suffers from high variance or matrix singularity when predictors are collinear ($p > n$).
- **Ridge:** Minimizes $\text{RSS} + \lambda \sum \beta_j^2$ with closed-form $\hat{\beta}_{\text{Ridge}} = (X^T X + \lambda I)^{-1} X^T y$. Introduces slight bias to drastically lower variance and guarantees invertibility for any $\lambda > 0$.

### Key Properties & Usage Notes
- **Assumptions:** Assumes linearity, error independence, and homoscedasticity, while **relaxing the no-multicollinearity assumption** of OLS.
- **Feature Scaling:** Input features **must be standardized** (mean $0$, variance $1$) prior to training so the L2 penalty treats all coefficients fairly.
- **Hyperparameter Tuning ($\lambda$):** Selected empirically via **$k$-fold cross-validation** or efficient **Leave-One-Out / Generalized Cross-Validation** (`RidgeCV`).
- **Categorical & Continuous Inputs:** Supports both after standardizing continuous features and encoding categorical features (e.g., One-Hot Encoding without needing to drop the first column).
- **Time-Series Forecasting:** Applicable using lag features ($y_{t-1}, y_{t-2}, \dots$), rolling statistics, and calendar features—evaluated with walk-forward `TimeSeriesSplit` validation.

---

## 5. Practical Guidelines & Comparisons

- **Comparing Different Metrics (e.g., RMSE vs. MAE):** Never compare Model A's RMSE directly against Model B's MAE. Evaluate both models on the **exact same validation set using the same metric** aligned with business cost (RMSE when large outliers are costly; MAE when typical error matters most).
- **Comparing Hyperparameters ($\alpha$ / $\lambda$):** Hyperparameter values alone do not indicate model quality—always compare regularized models using out-of-sample cross-validation scores after feature standardization.
- **Limitations of Regularized Linear Models:** Still assume linear relationships (unless non-linear features are engineered), require careful tuning of $\lambda$, and remain sensitive to target outliers when using squared-error loss.
