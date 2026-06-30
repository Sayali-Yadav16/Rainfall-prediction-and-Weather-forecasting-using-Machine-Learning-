import os
from dotenv import load_dotenv

load_dotenv()

class Config:
    SECRET_KEY = os.environ.get('SECRET_KEY') or 'rainfall-prediction-secret-key'
    
    # Database configuration
    MYSQL_HOST = os.environ.get('MYSQLHOST') or os.environ.get('MYSQL_HOST') or 'localhost'
    MYSQL_USER = os.environ.get('MYSQLUSER') or os.environ.get('MYSQL_USER') or 'root'
    MYSQL_PASSWORD = os.environ.get('MYSQLPASSWORD') or os.environ.get('MYSQL_PASSWORD') or 'sayali@123'
    MYSQL_DB = os.environ.get('MYSQLDATABASE') or os.environ.get('MYSQL_DB') or 'rainfall_prediction'
    MYSQL_PORT = int(os.environ.get('MYSQLPORT') or os.environ.get('MYSQL_PORT') or 3306)
    MYSQL_CURSORCLASS = 'DictCursor'
    
    # Indian cities for multi-location support
    INDIAN_CITIES = [
        'Mumbai', 'Delhi', 'Bangalore', 'Chennai', 'Kolkata',
        'Hyderabad', 'Pune', 'Ahmedabad', 'Jaipur', 'Lucknow'
    ]
    
    # Model configurations
    MODEL_PATH = 'models/saved_models/'
    ENSEMBLE_WEIGHTS = {
        'logistic_regression': 0.2,
        'random_forest': 0.3,
        'gradient_boosting': 0.25,
        'xgboost': 0.25
    }
    
    # Gemini AI Configuration
    GEMINI_API_KEY = os.environ.get('GEMINI_API_KEY') or ''