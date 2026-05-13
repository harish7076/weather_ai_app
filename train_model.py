import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.preprocessing import StandardScaler
import joblib

print("=" * 50)
print("🌤 Weather AI Model Training")
print("=" * 50)

print("\n📊 Loading dataset...")
data = pd.read_csv("weather.csv")

print(f"✅ Loaded {len(data)} records")
print("\nFirst few records:")
print(data.head())


print("\n🔧 Engineering features...")
data['temp_humidity_interaction'] = data['temperature'] * data['humidity'] / 100


feature_columns = [
    'temperature', 
    'humidity', 
    'pressure', 
    'wind_speed',
    'temp_humidity_interaction'
]

X = data[feature_columns]
y = data['next_day_temp']

print(f"\n📈 Features: {feature_columns}")
print(f"🎯 Target: next_day_temp")


X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)


scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print("\n🤖 Training Linear Regression model...")
model = LinearRegression()
model.fit(X_train_scaled, y_train)


y_pred_train = model.predict(X_train_scaled)
y_pred_test = model.predict(X_test_scaled)

train_mae = mean_absolute_error(y_train, y_pred_train)
test_mae = mean_absolute_error(y_test, y_pred_test)
train_r2 = r2_score(y_train, y_pred_train)
test_r2 = r2_score(y_test, y_pred_test)

print("\n📊 Model Performance:")
print(f"Training MAE: {train_mae:.3f}°C")
print(f"Testing MAE: {test_mae:.3f}°C")
print(f"Training R²: {train_r2:.3f}")
print(f"Testing R²: {test_r2:.3f}")


print("\n🎯 Feature Coefficients:")
for feature, coef in zip(feature_columns, model.coef_):
    print(f"{feature:30s}: {coef:+.3f}")

print(f"\nIntercept: {model.intercept_:+.3f}")


print("\n💾 Saving model and scaler...")
joblib.dump(model, "model.pkl")
joblib.dump(scaler, "scaler.pkl")
print("✅ Model saved as 'model.pkl'")
print("✅ Scaler saved as 'scaler.pkl'")


print("\n🧪 Test prediction...")
sample_raw = np.array([[30, 70, 1012, 5, 30*70/100]])  # 5 features
sample_scaled = scaler.transform(sample_raw)
prediction = model.predict(sample_scaled)[0]
print(f"Input: Temp=30°C, Humidity=70%, Pressure=1012hPa, Wind=5m/s")
print(f"Predicted next day temperature: {prediction:.2f}°C")

print("\n" + "=" * 50)
print("✅ Training completed successfully!")
print("=" * 50)