import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LinearRegression
# --- 1. Synthetic Data Generation ---
np.random.seed(42) # for reproducibility
num_days = 365
dates = pd.to_datetime(pd.date_range(start='2023-01-01', periods=num_days))
temperature = np.random.normal(loc=15, scale=5, size=num_days) # Average temperature with some variation
precipitation = np.random.uniform(low=0, high=10, size=num_days) # Rainfall in mm
events = np.random.choice(['No Event', 'Festival', 'Concert', 'Sporting Event'], size=num_days, p=[0.8, 0.05, 0.05, 0.1])
ridership = 1000 + 50*temperature - 10*precipitation + 200*(events != 'No Event') + np.random.normal(0, 100, num_days) # Simulate ridership based on factors
ridership = np.maximum(0, ridership) # Ensure ridership is non-negative
data = {
    'Date': dates,
    'Temperature': temperature,
    'Precipitation': precipitation,
    'Event': events,
    'Ridership': ridership
}
df = pd.DataFrame(data)
# --- 2. Data Cleaning and Feature Engineering ---
# One-hot encode the 'Event' column
df = pd.get_dummies(df, columns=['Event'], prefix='Event')
# --- 3. Model Training ---
X = df[['Temperature', 'Precipitation', 'Event_Concert', 'Event_Festival', 'Event_Sporting Event']]
y = df['Ridership']
model = LinearRegression()
model.fit(X, y)
# --- 4. Prediction and Evaluation (Simplified) ---
# This is a simplified example; a more robust evaluation would involve train/test split and metrics
predictions = model.predict(X)
# In a real-world scenario, you would use a test set here for evaluation.
# --- 5. Visualization ---
plt.figure(figsize=(12, 6))
plt.plot(df['Date'], y, label='Actual Ridership')
plt.plot(df['Date'], predictions, label='Predicted Ridership')
plt.xlabel('Date')
plt.ylabel('Ridership')
plt.title('Actual vs. Predicted Public Transit Ridership')
plt.legend()
plt.grid(True)
plt.tight_layout()
output_filename = 'ridership_prediction.png'
plt.savefig(output_filename)
print(f"Plot saved to {output_filename}")
plt.figure(figsize=(10,6))
sns.regplot(x=df['Temperature'], y=df['Ridership'])
plt.xlabel("Temperature")
plt.ylabel("Ridership")
plt.title("Ridership vs Temperature")
plt.tight_layout()
output_filename = 'temp_ridership.png'
plt.savefig(output_filename)
print(f"Plot saved to {output_filename}")