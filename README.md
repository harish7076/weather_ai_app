# Weather AI App 🌤️

A machine learning web application that predicts temperature based on weather parameters using Linear Regression.

## 🚀 Features

- Real-time temperature prediction using trained ML model
- User-friendly web interface built with Flask
- Input parameters: Humidity, Wind Speed, Precipitation, Atmospheric Pressure
- Instant predictions with high accuracy

## 📋 Prerequisites

- Python 3.7 or higher
- pip package manager

## structure
├── app.py                 # Flask web application
├── train_model.py        # ML model training script
├── requirements.txt      # Python dependencies
├── model.pkl            # Trained ML model
├── scaler.pkl           # Feature scaler
├── weather.csv          # Training dataset
├── templates/
│   ├── index.html       # Input form page
│   └── result.html      # Prediction results page
└── .env                 # Environment variables (not in repo)weather_ai_app.git
cd weather_ai_app


🔧 Dependencies

Flask - Web framework
pandas - Data manipulation
scikit-learn - Machine learning
numpy - Numerical computations
python-dotenv - Environment variable management

🤖 Model Details

Algorithm: Linear Regression
Features: Humidity, Wind Speed, Precipitation, Pressure
Target: Temperature
Preprocessing: StandardScaler for feature normalization
📊 Dataset Format

The weather.csv file should contain:

Humidity
Wind_Speed
Precipitation
Pressure
Temperature (target variable)
