# Rainfall Prediction App - Detailed Calculations & Formulas

## Table of Contents
1. [Project Overview](#project-overview)
2. [Data Preprocessing & Feature Extraction](#data-preprocessing--feature-extraction)
3. [Individual Models & Algorithms](#individual-models--algorithms)
4. [Model Ensemble & Voting Mechanism](#model-ensemble--voting-mechanism)
5. [Evaluation Metrics](#evaluation-metrics)
6. [Complete Prediction Pipeline](#complete-prediction-pipeline)

---

## Project Overview

**Objective**: Binary classification to predict rainfall (Rain/No Rain)

**Input Features**: 
- Temperature (°C)
- Humidity (%)
- Pressure (hPa)
- Wind Speed (m/s)

**Data Source**: Open-Meteo Historical Weather API for 10 Indian cities over 3 years

**Output**: Rain probability (0-1) and binary prediction (Rain/No Rain)

---

## Data Preprocessing & Feature Extraction

### 1. Data Collection

**Source**: Open-Meteo Archive API  
**Endpoint**: `https://archive-api.open-meteo.com/v1/archive`

**Parameters**:
```
latitude, longitude, start_date, end_date
daily_variables: 
  - temperature_2m_mean (Mean temperature)
  - relative_humidity_2m_mean (Mean relative humidity)
  - surface_pressure_mean (Mean surface pressure)
  - wind_speed_10m_max (Maximum 10m wind speed)
  - precipitation_sum (Total daily precipitation)
timezone: Asia/Kolkata
```

**Time Period**: 3 years of historical data (~1095 days)

### 2. Feature Engineering

Raw features extracted from API:
```
Temperature (T) = temperature_2m_mean [°C]
Humidity (H) = relative_humidity_2m_mean [%]
Pressure (P) = surface_pressure_mean [hPa]
Wind Speed (W) = wind_speed_10m_max [m/s]
```

### 3. Target Variable Creation

**Formula**:
$$\text{is\_rainy} = \begin{cases} 
1 & \text{if } \text{precipitation} > 1.0 \text{ mm} \\
0 & \text{otherwise}
\end{cases}$$

This binary threshold of 1.0mm distinguishes rainy days from dry days.

### 4. Missing Data Handling

**Mean Imputation**:
$$X_{\text{imputed}} = X_{\text{original}}$$
where any NaN values are replaced with:
$$\text{NaN} \rightarrow \overline{X} = \frac{1}{n}\sum_{i=1}^{n} X_i$$

For target variable:
$$y_{\text{imputed}} = \begin{cases}
y_{\text{original}} & \text{if not NaN} \\
0 & \text{if NaN (assumed no rain)}
\end{cases}$$

### 5. Fallback Synthetic Data Generation

If API fails, synthetic data is generated using weighted rain score formula:

**Rain Score Calculation**:
$$\text{RainScore} = \min(1, \max(0, S + \epsilon))$$

where:
$$S = 0.4 \cdot \text{NormHumidity} + 0.25 \cdot \text{NormPressure} + 0.15 \cdot \text{NormTemp} + 0.2 \cdot \text{NormWind}$$

**Component Normalization**:
- $\text{NormHumidity} = \frac{H - 40}{60}$ (Humidity normalized to 40-100 range, clipped to [0,1])
- $\text{NormPressure} = \frac{1020 - P}{20}$ (Inverse pressure effect, clipped to [0,1])
- $\text{NormTemp} = \frac{T - 20}{15}$ (Temperature effect, clipped to [0,1])
- $\text{NormWind} = \frac{W - 5}{20}$ (Wind speed effect, clipped to [0,1])
- $\epsilon \sim \mathcal{N}(0, 0.1)$ (Gaussian noise for randomness)

**Rainfall Generation**:
$$\text{rainfall} \sim \text{Binomial}(p = \text{RainScore}, n = 1)$$

This generates binary rain(0) or no-rain(1) based on the probability score.

**Dataset Parameters**:
- Samples generated: 10,000
- Temperature distribution: $\mathcal{N}(\mu=28, \sigma=6)$
- Humidity distribution: $\mathcal{N}(\mu=65, \sigma=18)$
- Pressure distribution: $\mathcal{N}(\mu=1010, \sigma=8)$
- Wind Speed: $|\mathcal{N}(\mu=12, \sigma=6)|$ (absolute value for positive wind speeds)

### 6. Feature Scaling

**StandardScaler (applies only to Logistic Regression)**:

$$X_{\text{scaled}} = \frac{X - \mu}{\sigma}$$

where:
- $\mu$ = mean of feature X in training data
- $\sigma$ = standard deviation of feature X in training data

**Applied to**: 
- Logistic Regression (requires normalized features)
- NOT applied to tree-based models (RF, GB, XGBoost - they're scale-invariant)

### 7. Train-Test Split

**Strategy**: Stratified 80-20 split with fixed random seed

$$\text{Train set} : \text{Test set} = 80\% : 20\%$$

```python
train_test_split(X, y, test_size=0.2, random_state=42)
```

---

## Individual Models & Algorithms

### 1. Logistic Regression

**Algorithm**: Binary Logistic Classification with L2 Regularization

**Mathematical Model**:

$$P(y=1|X) = \sigma(\mathbf{w}^T \mathbf{x} + b)$$

where sigmoid function:
$$\sigma(z) = \frac{1}{1 + e^{-z}}$$

**Parameters**:
- Weights: $\mathbf{w} = [w_1, w_2, w_3, w_4]$ (one per feature)
- Bias: $b$ (intercept)
- Regularization: L2 penalty (Ridge)

**Loss Function** (Binary Cross-Entropy with L2 Regularization):

$$\mathcal{L} = -\frac{1}{n}\sum_{i=1}^{n}[y_i \log(\hat{y}_i) + (1-y_i)\log(1-\hat{y}_i)] + \lambda \sum_{j=1}^{p} w_j^2$$

where:
- $n$ = number of samples
- $y_i$ = true label for sample i
- $\hat{y}_i = P(y=1|X_i)$ = predicted probability
- $\lambda$ = regularization strength
- $p$ = number of features

**Hyperparameters**:
```
max_iter: 1000 (maximum iterations for convergence)
random_state: 42 (reproducibility)
penalty: 'l2' (Ridge regularization, default)
solver: 'lbfgs' (default optimization algorithm)
```

**Prediction**:
$$\hat{y} = \begin{cases}
1 & \text{if } P(y=1|X) > 0.5 \\
0 & \text{otherwise}
\end{cases}$$

**Output**:
- `predict_proba()` returns: $[P(y=0), P(y=1)]$ - probability for each class
- We use $P(y=1)$ for ensemble averaging

---

### 2. Random Forest Classifier

**Algorithm**: Ensemble of decision trees with bootstrap aggregating

**Architecture**:
- Number of trees: 100
- Max depth: 10 (limits tree complexity)
- Random seed: 42
- Parallelization: n_jobs=-1 (use all CPU cores)

**Training Process**:

For each of 100 trees:

1. **Bootstrap Sampling**: Create bootstrap dataset by random sampling with replacement:
   $$D_i = \{(X_j, y_j) : j \in \text{random sample with replacement from } \{1..n\}\}$$

2. **Tree Building**: Grow decision tree on $D_i$ using Gini impurity minimization:
   $$\text{Gini}(p) = 1 - \sum_{k=1}^{K} p_k^2$$
   
   where $p_k$ = proportion of class k samples

3. **Split Selection**: At each node, find feature and threshold that minimizes:
   $$\text{Gini}_{\text{split}} = \frac{N_L}{N} \text{Gini}(L) + \frac{N_R}{N} \text{Gini}(R)$$
   
   where L, R = left and right child nodes after split

**Prediction**:

$$P(y=1|X) = \frac{1}{100}\sum_{t=1}^{100} \hat{y}_t(X)$$

where $\hat{y}_t(X)$ = prediction from tree t (0 or 1)

Then:
$$\text{pred} = \begin{cases}
1 & \text{if } P(y=1|X) > 0.5 \\
0 & \text{otherwise}
\end{cases}$$

**Feature Importance** (used in ensemble):

For each feature:
$$\text{Importance}_f = \frac{\sum_{\text{nodes using } f} (\text{impurity decrease}) \times (\text{# samples at node})}{N}$$

where impurity decrease = improvement in Gini index caused by split on feature f

Sum of all feature importances = 1.0

---

### 3. Gradient Boosting Classifier

**Algorithm**: Sequential ensemble of decision trees that learns from previous trees' errors

**Architecture**:
- Number of boosting rounds: 100
- Tree depth: 3 (default, controls complexity)
- Learning rate: default 0.1
- Random seed: 42

**Sequential Learning Process**:

**Initialization**:
$$F_0(X) = \arg\min_c \sum_{i=1}^{n} L(y_i, c)$$

For binary classification, this is typically $\log(\text{odds})$

**Iterative Update** (for rounds m = 1 to 100):

1. **Compute residuals** (negative gradient of loss):
   $$r_{im} = -\frac{\partial L(y_i, F_{m-1}(X_i))}{\partial F_{m-1}(X_i)}$$

2. **Fit new tree** to residuals:
   $$h_m(X) = \arg\min_h \sum_{i=1}^{n} (r_{im} - h(X_i))^2$$

3. **Line search for optimal step size** (learning rate scaling):
   $$\gamma_m = \arg\min_\gamma \sum_{i=1}^{n} L(y_i, F_{m-1}(X_i) + \gamma h_m(X_i))$$

4. **Update prediction**:
   $$F_m(X) = F_{m-1}(X) + \eta \cdot \gamma_m \cdot h_m(X)$$
   
   where $\eta = 0.1$ (learning rate parameter)

**Final Output**:
$$F_{100}(X) = F_0(X) + \sum_{m=1}^{100} \eta \cdot \gamma_m \cdot h_m(X)$$

**Loss Function** (Binary Log Loss):
$$L(y, \hat{y}) = -[y \log(\hat{y}) + (1-y)\log(1-\hat{y})]$$

**Prediction**:
$$P(y=1|X) = \frac{1}{1 + e^{-F_{100}(X)}}$$

$$\hat{y} = \begin{cases}
1 & \text{if } P(y=1|X) > 0.5 \\
0 & \text{otherwise}
\end{cases}$$

---

### 4. XGBoost Classifier

**Algorithm**: Extreme Gradient Boosting - optimized gradient boosting with regularization

**Architecture**:
- Boosting rounds: 100
- Max tree depth: 5 (deeper than GB for feature interaction)
- Learning rate: 0.1
- Eval metric: 'logloss' (binary cross-entropy)
- Random seed: 42
- Parallelization: n_jobs=-1

**Objective Function**:

$$\mathcal{L}(t) = \sum_{i=1}^{n} L(y_i, \hat{y}_i^{(t)}) + \sum_{k=1}^{t} \Omega(f_k)$$

where:
- $L$ = loss function (logloss for binary classification)
- $\Omega(f_k)$ = regularization term of tree k

**Regularization Terms**:

$$\Omega(f_k) = \gamma T_k + \frac{\lambda}{2}\sum_{j=1}^{T_k} w_j^2$$

where:
- $T_k$ = number of leaves in tree k
- $\gamma$ = complexity penalty per leaf
- $w_j$ = weight of leaf j
- $\lambda$ = L2 regularization parameter

**Gain-based Split Selection**:

For a proposed split, compute gain:
$$\text{Gain} = \frac{1}{2}\left[\frac{G_L^2}{H_L + \lambda} + \frac{G_R^2}{H_R + \lambda} - \frac{(G_L + G_R)^2}{H_L + H_R + \lambda}\right] - \gamma$$

where:
- $G_L, G_R$ = sum of gradients in left and right child
- $H_L, H_R$ = sum of Hessian (second derivative) in left and right child

**Iterative Update**:

For each round m (1 to 100):

$$\hat{y}_i^{(m)} = \hat{y}_i^{(m-1)} + \eta \cdot f_m(X_i)$$

where $\eta = 0.1$ (learning rate)

**Final Prediction**:
$$F_{100}(X) = \sum_{m=1}^{100} 0.1 \cdot f_m(X)$$

$$P(y=1|X) = \frac{1}{1 + e^{-F_{100}(X)}}$$

$$\hat{y} = \begin{cases}
1 & \text{if } P(y=1|X) > 0.5 \\
0 & \text{otherwise}
\end{cases}$$

**Key Advantages over GB**:
- Better regularization ($\gamma$, $\lambda$ parameters)
- Hessian second derivative for better curvature estimation
- Built-in parallel and distributed computing
- Better handling of sparse data
- Pruning (removes splits with negative gain)

---

## Model Ensemble & Voting Mechanism

### Ensemble Architecture

The project uses **Weighted Probability Ensemble** combining all 4 models.

**Model Weights**:
```
logistic_regression: 0.2  (20%)
random_forest:       0.3  (30%)
gradient_boosting:   0.3  (30%)
xgboost:             0.2  (20%)
```

Weights sum to 1.0 for normalization.

### Ensemble Probability Calculation

**Formula**:

$$P_{\text{ensemble}} = \sum_{i=1}^{4} w_i \cdot P_i$$

where:
- $w_i$ = weight of model i
- $P_i$ = predicted probability from model i for class 1 (rain)

**Expanded Form**:

$$P_{\text{ensemble}} = 0.2 \cdot P_{\text{LR}} + 0.3 \cdot P_{\text{RF}} + 0.3 \cdot P_{\text{GB}} + 0.2 \cdot P_{\text{XGB}}$$

**Numerical Output Range**: [0, 1] (probability score)

**Range Clipping**: Results are naturally in [0,1] due to all input probabilities being in [0,1]

### Final Ensemble Prediction

**Binary Decision Rule**:

$$\hat{y}_{\text{ensemble}} = \begin{cases}
1 \text{ (Rain)} & \text{if } P_{\text{ensemble}} \geq 0.5 \\
0 \text{ (No Rain)} & \text{if } P_{\text{ensemble}} < 0.5
\end{cases}$$

### Confidence Score Calculation

**Formula** (measures agreement/consensus among models):

$$\text{Confidence} = 1 - \text{std}(\{P_1, P_2, P_3, P_4\})$$

where:
$$\text{std}(\{P_i\}) = \sqrt{\frac{1}{4}\sum_{j=1}^{4}(P_j - \overline{P})^2}$$

and:
$$\overline{P} = \frac{1}{4}\sum_{j=1}^{4} P_j = P_{\text{ensemble}}$$

**Interpretation**:
- **High confidence** (close to 1): All models agree on the prediction
- **Low confidence** (close to 0): Models disagree; high intermodel variance
- **Range**: [0, 1]

**Mathematical Intuition**:
- When all models give similar probabilities, std ≈ 0 → Confidence ≈ 1 ✓
- When models disagree, std is large → Confidence is low ✓
- Upper bound of std is 0.25 (when P_i ∈ {0, 1}).

---

## Evaluation Metrics

All metrics are calculated using sklearn implementations on the test set (20% of data).

### 1. Accuracy

**Formula**:
$$\text{Accuracy} = \frac{\text{TP} + \text{TN}}{\text{TP} + \text{TN} + \text{FP} + \text{FN}}$$

where:
- TP = True Positives (correctly predicted rain)
- TN = True Negatives (correctly predicted no rain)
- FP = False Positives (predicted rain when no rain)
- FN = False Negatives (predicted no rain when rain)

**Range**: [0, 1] or [0%, 100%]  
**Interpretation**: Overall correctness of predictions

---

### 2. Precision (Positive Predictive Value)

**Formula**:
$$\text{Precision} = \frac{\text{TP}}{\text{TP} + \text{FP}}$$

**Range**: [0, 1]  
**Interpretation**: Of all predicted rain days, how many actually had rain?  
**Use Case**: Important when false alarms are costly (e.g., unnecessary harvesting)

---

### 3. Recall (Sensitivity / True Positive Rate)

**Formula**:
$$\text{Recall} = \frac{\text{TP}}{\text{TP} + \text{FN}}$$

**Range**: [0, 1]  
**Interpretation**: Of all actual rain days, how many did we correctly predict?  
**Use Case**: Important when missing rainfall is risky (e.g., drought planning)

---

### 4. F1 Score (Harmonic Mean)

**Formula**:
$$\text{F1} = 2 \cdot \frac{\text{Precision} \cdot \text{Recall}}{\text{Precision} + \text{Recall}}$$

Alternative form:
$$\text{F1} = \frac{2 \cdot \text{TP}}{2 \cdot \text{TP} + \text{FP} + \text{FN}}$$

**Range**: [0, 1]  
**Interpretation**: Balanced metric combining precision and recall  
**Use Case**: Best for imbalanced datasets, weighs both false positives and false negatives equally

---

## Complete Prediction Pipeline

### End-to-End Prediction Process

**Input**:
```
features = [temperature, humidity, pressure, wind_speed]
```

### Step 1: Feature Scaling

Only for Logistic Regression:
$$X_{\text{scaled}} = \frac{X - \mu_{\text{train}}}{\sigma_{\text{train}}}$$

where $\mu$ and $\sigma$ are from training data (fitted in StandardScaler)

### Step 2: Individual Model Predictions

For each of 4 models, call `predict_proba()`:

**Logistic Regression**:
$$P_{\text{LR}} = \sigma(\mathbf{w}^T X_{\text{scaled}} + b)$$

**Random Forest**:
$$P_{\text{RF}} = \frac{1}{100}\sum_{t=1}^{100} \text{TreePrediction}_t(X)$$

**Gradient Boosting**:
$$P_{\text{GB}} = \text{sigmoid}(\sum_{m=1}^{100} 0.1 \cdot h_m(X))$$

**XGBoost**:
$$P_{\text{XGB}} = \text{sigmoid}(\sum_{m=1}^{100} 0.1 \cdot f_m(X))$$

### Step 3: Ensemble Probability Calculation

$$P_{\text{ensemble}} = 0.2 P_{\text{LR}} + 0.3 P_{\text{RF}} + 0.3 P_{\text{GB}} + 0.2 P_{\text{XGB}}$$

### Step 4: Final Prediction

$$\hat{y} = \begin{cases}
\text{True} & \text{if } P_{\text{ensemble}} \geq 0.5 \\
\text{False} & \text{if } P_{\text{ensemble}} < 0.5
\end{cases}$$

### Step 5: Confidence Scoring

$$\text{Confidence} = 1 - \sqrt{\frac{1}{4}\sum_{j=1}^{4}(P_j - P_{\text{ensemble}})^2}$$

### Step 6: Feature Importance Extraction

From Random Forest feature importances (used as representative):
$$\text{Importance}_f = \frac{\sum_{\text{nodes using } f} (\text{Gini decrease}) \times (\text{# samples at node})}{\text{Total samples}}$$

### Output Structure

```json
{
  "final_prediction": boolean,           // True = Rain, False = No Rain
  "ensemble_probability": float,         // P_ensemble ∈ [0, 1]
  "confidence_score": float,             // Confidence ∈ [0, 1]
  "model_predictions": {
    "logistic_regression": boolean,
    "random_forest": boolean,
    "gradient_boosting": boolean,
    "xgboost": boolean
  },
  "model_probabilities": {
    "logistic_regression": float,        // P_LR ∈ [0, 1]
    "random_forest": float,              // P_RF ∈ [0, 1]
    "gradient_boosting": float,          // P_GB ∈ [0, 1]
    "xgboost": float                     // P_XGB ∈ [0, 1]
  },
  "feature_importance": {
    "Temperature": float,
    "Humidity": float,
    "Pressure": float,
    "Wind Speed": float
  }
}
```

---

## Summary Table

| Aspect | Formula/Formula Component |
|--------|---------------------------|
| **Data Split** | 80% train, 20% test |
| **Missing Data** | Mean imputation per feature |
| **Rainfall Definition** | precipitation > 1.0 mm |
| **LR Probability** | $\sigma(\mathbf{w}^T X + b) = \frac{1}{1+e^{-(\mathbf{w}^T X + b)}}$ |
| **RF Probability** | Average of 100 tree predictions |
| **GB Probability** | $\sigma(\sum_{m=1}^{100} 0.1 h_m(X))$ |
| **XGB Probability** | $\sigma(\sum_{m=1}^{100} 0.1 f_m(X))$ |
| **Ensemble Probability** | $0.2P_{LR} + 0.3P_{RF} + 0.3P_{GB} + 0.2P_{XGB}$ |
| **Final Prediction** | $\hat{y} = 1$ if $P_{ens} \geq 0.5$ else 0 |
| **Confidence** | $1 - \text{std}(P_1, P_2, P_3, P_4)$ |
| **Accuracy** | $\frac{TP+TN}{TP+TN+FP+FN}$ |
| **Precision** | $\frac{TP}{TP+FP}$ |
| **Recall** | $\frac{TP}{TP+FN}$ |
| **F1 Score** | $2 \cdot \frac{P \cdot R}{P + R}$ |

---

## Hyperparameter Summary

### Logistic Regression
- `max_iter`: 1000 (convergence iterations)
- `penalty`: 'l2' (Ridge regularization)
- `random_state`: 42

### Random Forest
- `n_estimators`: 100 trees
- `max_depth`: 10
- `random_state`: 42
- `n_jobs`: -1 (all CPU cores)

### Gradient Boosting
- `n_estimators`: 100 boosting rounds
- `max_depth`: 3 (default, internal tree depth)
- `learning_rate`: 0.1
- `random_state`: 42

### XGBoost
- `n_estimators`: 100 boosting rounds
- `max_depth`: 5
- `learning_rate`: 0.1
- `eval_metric`: 'logloss'
- `random_state`: 42
- `n_jobs`: -1

### Ensemble
- Weights: [0.2, 0.3, 0.3, 0.2] (LR, RF, GB, XGB)
- Decision threshold: 0.5

---

## Key Insights

1. **Weighted Ensemble Approach**: Gives RF and GB higher weight (30% each) as they typically perform better on non-linear weather relationships
2. **Feature Scaling**: Only applied to LR (requires normalized inputs); tree models are scale-invariant
3. **Confidence Metric**: Uses model disagreement as a proxy for prediction uncertainty
4. **Fallback Mechanism**: Synthetic data generation ensures system works even if API fails
5. **Binary Classification**: Simplifies to rain/no rain with 1.0mm threshold based on meteorological standards
6. **3-Year Training**: Captures seasonal patterns and climate variability

