import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error
from sklearn.metrics import r2_score
import matplotlib.pyplot as plt
import joblib
# Load the dataset
df = pd.read_csv('data.csv')

# Inspect the data
print("Data shape:", df.shape)
print("Data types:")
print(df.dtypes)
print("First few rows:")
print(df.head())

# Select numeric features and target
numeric_cols = df.select_dtypes(include=[float, int]).columns
print("Numeric columns:", list(numeric_cols))

# Assume 'price' is the target
if 'price' not in df.columns:
    print("No 'price' column found.")
    exit()

y = df['price']
X = df[numeric_cols].drop('price', axis=1)

# Split the data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Create and train the linear regression model
model = LinearRegression()
model.fit(X_train, y_train)

# Make predictions on the test set
y_pred = model.predict(X_test)

# Evaluate the model
mse = mean_squared_error(y_test, y_pred)
print(f'Mean Squared Error: {mse}')

# Print model coefficients
print('Coefficients:', model.coef_)
print('Intercept:', model.intercept_)

# Save the model
joblib.dump(model, 'house_price_model.pkl')
print('Model saved as house_price_model.pkl')
print("R2 Score:", r2_score(y_test, y_pred))
plt.figure(figsize=(6,4))
plt.scatter(y_test, y_pred, color='blue', alpha=0.5)
plt.xlabel('Actual Prices')
plt.ylabel('Predicted Prices')
plt.title('Actual vs Predicted House Prices')
plt.savefig('actual_vs_predicted.png')
print('Plot saved as actual_vs_predicted.png')