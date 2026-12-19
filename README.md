# Housing Price Prediction

A regression model that predicts the median house value of California census districts, and explains which factors drive price.

**Tools:** Python, pandas, scikit-learn, matplotlib · **Notebook:** [`housing_price_prediction.ipynb`](housing_price_prediction.ipynb)

## Results

| Model | 5-fold CV RMSE |
|---|---|
| Linear regression | $68,536 |
| Random forest | $50,526 |
| **Gradient boosting** | **$46,042** |

On the held-out test set (20% of districts), gradient boosting reaches **R² = 0.85** with a mean absolute error of **$29,966**, against $88,227 for a baseline that predicts the median price (66% lower).

![Model results](images/model_results.png)

## What drives price

- **Location:** shuffling latitude or longitude raises the error by about $37k each, capturing the coastal premium around Los Angeles and the Bay Area.
- **Income:** median income is the strongest non-location predictor (+$32k error when shuffled).
- **Crowding:** people per household (+$13k) ranks above every raw count, which is why counts were converted to per-household ratios.

![Exploration](images/eda.png)

## Method

1. Explored the data and flagged two caps: house value at $500,001 (4.7% of districts) and housing age at 52.
2. Engineered ratio features: rooms per household, bedrooms per room, people per household.
3. Split train and test sets stratified by income band, then compared three models with 5-fold cross-validation inside a scikit-learn pipeline (imputation, scaling, one-hot encoding).
4. Evaluated the best model on the test set and explained it with permutation importance.

**Limitation:** error roughly doubles for districts at the price cap ($58k vs $29k), because their true value is unknown. A production model should use uncapped data or a censored-regression approach.

## Run it

```bash
pip install -r requirements.txt
jupyter notebook housing_price_prediction.ipynb
```

**Data source:** California Housing (1990 US Census), via [ageron/handson-ml2](https://github.com/ageron/handson-ml2/tree/master/datasets/housing).
