# House Price Prediction

This project implements a linear regression model to predict house prices using a dataset of house sales data.

## Dataset

The dataset contains 4600 house sales records with features such as:
- Bedrooms
- Bathrooms
- Square footage (living area, lot, above ground, basement)
- Floors
- Waterfront view
- View rating
- Condition
- Year built
- Year renovated

## Model

- **Algorithm**: Linear Regression
- **Features Used**: All numeric columns (13 features)
- **Target**: Price

## Evaluation

- Mean Squared Error (MSE): 986,921,767,056
- R² Score: 0.032 (explains 3.2% of variance)

## Files

- `house_price_prediction.py`: Main script to train and evaluate the model
- `data.csv`: Dataset (not included in repo for size reasons)
- `requirements.txt`: Python dependencies
- `house_price_model.pkl`: Trained model (generated after running script)
- `actual_vs_predicted.png`: Scatter plot of actual vs predicted prices (generated after running script)

## Usage

1. Install dependencies:
   ```
   pip install -r requirements.txt
   ```

2. Run the script:
   ```
   python house_price_prediction.py
   ```

This will train the model, print evaluation metrics, save the model, and generate a plot.

## Results

The linear regression model has limited predictive power (low R²), suggesting that more complex models or feature engineering may be needed for better accuracy.