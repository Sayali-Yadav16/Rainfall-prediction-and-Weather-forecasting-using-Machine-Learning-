import MySQLdb
import MySQLdb.cursors
from flask import g
from Config import Config

def get_db():
    """Get database connection"""
    if 'db' not in g:
        g.db = MySQLdb.connect(
            host=Config.MYSQL_HOST,
            user=Config.MYSQL_USER,
            passwd=Config.MYSQL_PASSWORD,
            db=Config.MYSQL_DB,
            port=getattr(Config, 'MYSQL_PORT', 3306),
            cursorclass=MySQLdb.cursors.DictCursor
        )
    return g.db

def close_db(e=None):
    """Close database connection"""
    db = g.pop('db', None)
    if db is not None:
        db.close()

def init_db():
    """Initialize database with schema"""
    from werkzeug.security import generate_password_hash
    db = get_db()
    cursor = db.cursor()
    
    with open('schema.sql', 'r') as f:
        current_command = []
        for line in f:
            line = line.strip()
            if not line or line.startswith('--'):
                continue
            
            current_command.append(line)
            if line.endswith(';'):
                command = " ".join(current_command)
                try:
                    cursor.execute(command)
                except Exception as e:
                    print(f"Error: {e} | Command: {command[:50]}")
                    raise e
                current_command = []
    
    # Ensure admin user has a proper password hash
    proper_hash = generate_password_hash('admin123')
    try:
        cursor.execute(
            "UPDATE admin_users SET password_hash = %s WHERE username = 'admin'",
            [proper_hash]
        )
    except Exception:
        pass
    
    db.commit()
    cursor.close()

def get_cities():
    """Get all Indian cities from database"""
    from decimal import Decimal
    from datetime import datetime
    
    db = get_db()
    cursor = db.cursor()
    cursor.execute("SELECT * FROM cities ORDER BY city_name")
    cities = cursor.fetchall()
    
    # Convert Decimal and datetime objects to JSON-serializable types
    converted_cities = []
    for city in cities:
        converted_city = {}
        for key, value in city.items():
            if isinstance(value, Decimal):
                converted_city[key] = float(value)
            elif isinstance(value, datetime):
                converted_city[key] = value.isoformat()
            else:
                converted_city[key] = value
        converted_cities.append(converted_city)
    
    return converted_cities

def save_prediction(data):
    """Save prediction request and results to database"""
    import numpy as np
    
    db = get_db()
    cursor = db.cursor()
    
    # Ensure predicted_class is an integer (0 or 1) for MySQL BOOLEAN column
    pred_val = data.get('predicted_class', 0)
    # Handle numpy bool types
    if isinstance(pred_val, np.bool_):
        predicted_class = int(pred_val)
    else:
        predicted_class = 1 if pred_val else 0
    
    # Insert prediction request
    query = """
    INSERT INTO prediction_requests 
    (city_id, user_ip, temperature, humidity, pressure, wind_speed, 
     predicted_probability, predicted_class, confidence_score, ensemble_score)
    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
    """
    
    try:
        cursor.execute(query, (
            data['city_id'],
            data['user_ip'],
            data['temperature'],
            data['humidity'],
            data['pressure'],
            data['wind_speed'],
            data['predicted_probability'],
            predicted_class,
            data['confidence_score'],
            data['ensemble_score']
        ))
    except Exception as e:
        db.rollback()
        print(f"Error inserting prediction request: {e}")
        raise e
    
    prediction_id = cursor.lastrowid
    
    # Insert individual model predictions
    model_preds = data.get('model_predictions', {})
    model_probs = data.get('model_probabilities', {})
    for model_name in model_preds:
        pred_val = model_preds.get(model_name, 0)
        # Handle numpy bool types
        if isinstance(pred_val, np.bool_):
            model_pred_class = int(pred_val)
        else:
            model_pred_class = 1 if pred_val else 0
        query = """
        INSERT INTO model_predictions 
        (prediction_request_id, model_name, prediction_probability, 
         prediction_class, confidence)
        VALUES (%s, %s, %s, %s, %s)
        """
        try:
            cursor.execute(query, (
                prediction_id,
                model_name,
                model_probs.get(model_name, 0),
                model_pred_class,
                data['confidence_score']
            ))
        except Exception as e:
            db.rollback()
            print(f"Error inserting model prediction for {model_name}: {e}")
            raise e
    
    db.commit()
    return prediction_id

def get_prediction_history(city_id=None, days=30):
    """Get prediction history for analytics"""
    from decimal import Decimal
    from datetime import datetime
    
    db = get_db()
    cursor = db.cursor()
    
    query = """
    SELECT pr.*, c.city_name 
    FROM prediction_requests pr
    JOIN cities c ON pr.city_id = c.id
    WHERE pr.created_at >= DATE_SUB(NOW(), INTERVAL %s DAY)
    """
    params = [days]
    
    if city_id:
        query += " AND pr.city_id = %s"
        params.append(city_id)
    
    query += " ORDER BY pr.created_at DESC"
    
    cursor.execute(query, params)
    predictions = cursor.fetchall()
    
    # Convert Decimal and datetime objects to JSON-serializable types
    converted_predictions = []
    for pred in predictions:
        converted_pred = {}
        for key, value in pred.items():
            if isinstance(value, Decimal):
                converted_pred[key] = float(value)
            elif isinstance(value, datetime):
                converted_pred[key] = value.isoformat()
            else:
                converted_pred[key] = value
        converted_predictions.append(converted_pred)
    
    return converted_predictions

def log_admin_action(admin_id, action, entity=None, details=None, ip_address=None):
    """Log an admin action to the activity_logs table"""
    db = get_db()
    cursor = db.cursor()
    query = """
    INSERT INTO activity_logs (admin_id, action, entity, details, ip_address)
    VALUES (%s, %s, %s, %s, %s)
    """
    try:
        cursor.execute(query, (admin_id, action, entity, details, ip_address))
        db.commit()
    except Exception as e:
        print(f"Failed to log admin action: {e}")

def get_admin_users():
    """Get all admin users"""
    db = get_db()
    cursor = db.cursor()
    cursor.execute("SELECT id, username, email, role, last_login, created_at FROM admin_users ORDER BY created_at DESC")
    return cursor.fetchall()

def get_activity_logs(limit=50):
    """Get recent activity logs"""
    from decimal import Decimal
    from datetime import datetime
    
    db = get_db()
    cursor = db.cursor()
    query = """
    SELECT al.*, au.username 
    FROM activity_logs al
    LEFT JOIN admin_users au ON al.admin_id = au.id
    ORDER BY al.created_at DESC
    LIMIT %s
    """
    cursor.execute(query, [limit])
    logs = cursor.fetchall()
    
    # Convert Decimal and datetime objects to JSON-serializable types
    converted_logs = []
    for log in logs:
        converted_log = {}
        for key, value in log.items():
            if isinstance(value, Decimal):
                converted_log[key] = float(value)
            elif isinstance(value, datetime):
                converted_log[key] = value.isoformat()
            else:
                converted_log[key] = value
        converted_logs.append(converted_log)
    
    return converted_logs

def fetch_city_historical_data(city_name, latitude, longitude):
    """
    Fetch historical weather data for a newly added city from Open-Meteo API
    and store it in the historical_weather table
    
    Returns: (success: bool, message: str, validation_report: dict or None)
    """
    import requests
    from datetime import datetime, timedelta
    
    db = get_db()
    cursor = db.cursor()
    
    try:
        # Get the city_id
        cursor.execute("SELECT id FROM cities WHERE city_name = %s", [city_name])
        city_result = cursor.fetchone()
        if not city_result:
            print(f"[FETCH DATA ERROR] City not found: {city_name}")
            return False, "City not found in database", None
        
        city_id = city_result['id']
        print(f"[FETCH DATA] City ID: {city_id}, Name: {city_name}")
        
        # Fetch 1 year of historical data
        end_date = (datetime.now() - timedelta(days=5)).strftime("%Y-%m-%d")
        start_date = (datetime.now() - timedelta(days=365)).strftime("%Y-%m-%d")
        
        url = "https://archive-api.open-meteo.com/v1/archive"
        params = {
            "latitude": latitude,
            "longitude": longitude,
            "start_date": start_date,
            "end_date": end_date,
            "daily": "temperature_2m_mean,relative_humidity_2m_mean,surface_pressure_mean,wind_speed_10m_max,precipitation_sum",
            "timezone": "Asia/Kolkata",
        }
        
        print(f"[FETCH DATA] Fetching historical data for {city_name} from {start_date} to {end_date}...")
        
        try:
            response = requests.get(url, params=params, timeout=30)
            response.raise_for_status()
            data = response.json()
        except requests.exceptions.Timeout:
            print(f"[FETCH DATA ERROR] Timeout fetching data from Open-Meteo")
            return False, "Timeout: Could not fetch data from Open-Meteo API", None
        except requests.exceptions.RequestException as req_error:
            print(f"[FETCH DATA ERROR] Request error: {req_error}")
            return False, f"Network error: {str(req_error)}", None
        
        daily = data.get("daily", {})
        if "time" not in daily or len(daily.get("time", [])) == 0:
            print(f"[FETCH DATA ERROR] No data returned from Open-Meteo API")
            return False, "No data returned from Open-Meteo API", None
        
        print(f"[FETCH DATA] Received {len(daily.get('time', []))} records from Open-Meteo")
        
        # Validate Open-Meteo data quality
        validation_report = validate_openmeteo_data(daily, city_name)
        
        # Prepare batch data
        batch_data = []
        
        for i, date in enumerate(daily.get("time", [])):
            temperature = daily.get("temperature_2m_mean", [])[i] if i < len(daily.get("temperature_2m_mean", [])) else None
            humidity = daily.get("relative_humidity_2m_mean", [])[i] if i < len(daily.get("relative_humidity_2m_mean", [])) else None
            pressure = daily.get("surface_pressure_mean", [])[i] if i < len(daily.get("surface_pressure_mean", [])) else None
            wind_speed = daily.get("wind_speed_10m_max", [])[i] if i < len(daily.get("wind_speed_10m_max", [])) else None
            precipitation = daily.get("precipitation_sum", [])[i] if i < len(daily.get("precipitation_sum", [])) else None
            
            # Only include complete records
            if all(v is not None for v in [temperature, humidity, pressure, wind_speed, precipitation]):
                is_rainy = 1 if precipitation > 1.0 else 0
                batch_data.append((city_id, date, temperature, humidity, pressure, wind_speed, precipitation, is_rainy))
        
        print(f"[FETCH DATA] Prepared {len(batch_data)} valid records for insertion")
        
        # Clear any existing data for this city first
        try:
            cursor.execute("DELETE FROM historical_weather WHERE city_id = %s", [city_id])
            print(f"[FETCH DATA] Cleared existing data for city {city_id}")
        except Exception as del_error:
            print(f"[FETCH DATA WARNING] Error clearing old data: {del_error}")
        
        # Batch insert all records at once
        if batch_data:
            try:
                cursor.executemany("""
                    INSERT INTO historical_weather 
                    (city_id, date, temperature, humidity, pressure, wind_speed, rainfall, is_rainy)
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
                """, batch_data)
                print(f"[FETCH DATA] Batch insert executed for {len(batch_data)} records")
            except Exception as insert_error:
                print(f"[FETCH DATA ERROR] Batch insert failed: {insert_error}")
                db.rollback()
                return False, f"Failed to insert data: {str(insert_error)}", None
        
        # Commit the transaction
        try:
            db.commit()
            print(f"[FETCH DATA] Transaction committed successfully")
        except Exception as commit_error:
            print(f"[FETCH DATA ERROR] Commit failed: {commit_error}")
            return False, f"Failed to commit data: {str(commit_error)}", None
        
        # Verify data was actually inserted (using same connection)
        try:
            cursor.execute("SELECT COUNT(*) as count FROM historical_weather WHERE city_id = %s", [city_id])
            result = cursor.fetchone()
            record_count = result['count'] if result else 0
            print(f"[FETCH DATA] Verification: {record_count} records exist for city {city_id}")
        except Exception as verify_error:
            print(f"[FETCH DATA WARNING] Could not verify insertion: {verify_error}")
            record_count = len(batch_data)
        
        return True, f"Successfully imported {len(batch_data)} historical weather records for {city_name}. Total dataset: {record_count} records", validation_report
        
    except Exception as e:
        print(f"[FETCH DATA ERROR] Unexpected error: {e}")
        import traceback
        traceback.print_exc()
        db.rollback()
        return False, f"Error: {str(e)}", None


def validate_openmeteo_data(daily, city_name):
    """
    Validate data returned from Open-Meteo API to ensure quality
    
    Returns: dict with validation report
    """
    temp_vals = daily.get("temperature_2m_mean", [])
    humidity_vals = daily.get("relative_humidity_2m_mean", [])
    pressure_vals = daily.get("surface_pressure_mean", [])
    wind_vals = daily.get("wind_speed_10m_max", [])
    precip_vals = daily.get("precipitation_sum", [])
    
    report = {
        "city": city_name,
        "total_records": len(daily.get("time", [])),
        "temperature": {
            "min": min(temp_vals) if temp_vals else None,
            "max": max(temp_vals) if temp_vals else None,
            "avg": sum(temp_vals) / len(temp_vals) if temp_vals else None,
            "valid": all(-50 < t < 70 for t in temp_vals) if temp_vals else False,
            "unit": "°C"
        },
        "humidity": {
            "min": min(humidity_vals) if humidity_vals else None,
            "max": max(humidity_vals) if humidity_vals else None,
            "avg": sum(humidity_vals) / len(humidity_vals) if humidity_vals else None,
            "valid": all(0 <= h <= 100 for h in humidity_vals) if humidity_vals else False,
            "unit": "%"
        },
        "pressure": {
            "min": min(pressure_vals) if pressure_vals else None,
            "max": max(pressure_vals) if pressure_vals else None,
            "avg": sum(pressure_vals) / len(pressure_vals) if pressure_vals else None,
            "valid": all(900 < p < 1100 for p in pressure_vals) if pressure_vals else False,
            "unit": "hPa"
        },
        "wind_speed": {
            "min": min(wind_vals) if wind_vals else None,
            "max": max(wind_vals) if wind_vals else None,
            "avg": sum(wind_vals) / len(wind_vals) if wind_vals else None,
            "valid": all(w >= 0 for w in wind_vals) if wind_vals else False,
            "unit": "km/h"
        },
        "precipitation": {
            "min": min(precip_vals) if precip_vals else None,
            "max": max(precip_vals) if precip_vals else None,
            "avg": sum(precip_vals) / len(precip_vals) if precip_vals else None,
            "rainy_days": sum(1 for p in precip_vals if p > 1.0) if precip_vals else 0,
            "precip_rainy_count": sum(1 for p in precip_vals if p > 1.0) if precip_vals else 0,
            "valid": all(p >= 0 for p in precip_vals) if precip_vals else False,
            "unit": "mm"
        }
    }
    
    # Build overall quality now that report is initialized
    report["overall_quality"] = {
        "all_parameters_valid": all([
            report.get("temperature", {}).get("valid", False),
            report.get("humidity", {}).get("valid", False),
            report.get("pressure", {}).get("valid", False),
            report.get("wind_speed", {}).get("valid", False),
            report.get("precipitation", {}).get("valid", False),
        ])
    }
    
    return report


def load_initial_data_from_csv(csv_path='models/weather_dataset.csv'):
    """
    Load initial weather data from CSV file into historical_weather table.
    Used to bootstrap the system with training data.
    
    Returns: (success: bool, message: str)
    """
    import pandas as pd
    import os
    
    if not os.path.exists(csv_path):
        return False, f"CSV file not found: {csv_path}"
    
    try:
        # Read CSV
        df = pd.read_csv(csv_path)
        required_cols = ['date', 'temperature', 'humidity', 'pressure', 'wind_speed', 'precipitation', 'city', 'is_rainy']
        
        if not all(col in df.columns for col in required_cols):
            return False, f"CSV missing required columns. Must have: {required_cols}"
        
        db = get_db()
        cursor = db.cursor()
        
        records_inserted = 0
        cities_processed = set()
        
        # Process each row
        for idx, row in df.iterrows():
            city_name = str(row['city']).strip()
            
            # Get or create city
            cursor.execute("SELECT id FROM cities WHERE city_name = %s", [city_name])
            city_result = cursor.fetchone()
            
            if not city_result:
                # Create city if it doesn't exist
                cursor.execute("""
                    INSERT INTO cities (city_name, state, latitude, longitude, avg_annual_rainfall)
                    VALUES (%s, %s, %s, %s, %s)
                """, (city_name, 'Unknown', 0, 0, 0))
                db.commit()
                cursor.execute("SELECT id FROM cities WHERE city_name = %s", [city_name])
                city_result = cursor.fetchone()
            
            city_id = city_result['id']
            cities_processed.add(city_name)
            
            # Insert or update historical weather record
            cursor.execute("""
                INSERT INTO historical_weather 
                (city_id, date, temperature, humidity, pressure, wind_speed, rainfall, is_rainy)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
                ON DUPLICATE KEY UPDATE
                temperature = VALUES(temperature),
                humidity = VALUES(humidity),
                pressure = VALUES(pressure),
                wind_speed = VALUES(wind_speed),
                rainfall = VALUES(rainfall),
                is_rainy = VALUES(is_rainy)
            """, (
                city_id,
                row['date'],
                float(row['temperature']),
                float(row['humidity']),
                float(row['pressure']),
                float(row['wind_speed']),
                float(row['precipitation']),
                int(row['is_rainy'])
            ))
            records_inserted += 1
        
        db.commit()
        cursor.close()
        
        message = f"✅ Successfully loaded {records_inserted} records from CSV for {len(cities_processed)} cities: {', '.join(cities_processed)}"
        return True, message
        
    except Exception as e:
        return False, f"Error loading CSV: {str(e)}"


def load_dataset_from_database():
    """
    Load all historical weather data from database and create a pandas dataframe
    for training models
    
    Returns: DataFrame with columns [temperature, humidity, pressure, wind_speed, is_rainy, city]
    """
    import pandas as pd
    
    db = get_db()
    cursor = db.cursor()
    
    query = """
    SELECT 
        hw.temperature,
        hw.humidity,
        hw.pressure,
        hw.wind_speed,
        hw.is_rainy,
        c.city_name as city
    FROM historical_weather hw
    JOIN cities c ON hw.city_id = c.id
    WHERE hw.temperature IS NOT NULL
        AND hw.humidity IS NOT NULL
        AND hw.pressure IS NOT NULL
        AND hw.wind_speed IS NOT NULL
    ORDER BY hw.date DESC
    """
    
    try:
        print(f"[LOAD DATASET] Querying database for historical weather data...")
        cursor.execute(query)
        rows = cursor.fetchall()
        
        print(f"[LOAD DATASET] Retrieved {len(rows)} rows from database")
        
        if not rows:
            print("[LOAD DATASET WARNING] No data found in historical_weather table")
            return pd.DataFrame()
        
        # Convert to DataFrame
        df = pd.DataFrame(rows)
        
        print(f"[LOAD DATASET] Loaded {len(df)} records from database")
        print(f"[LOAD DATASET] Shape: {df.shape}")
        print(f"[LOAD DATASET] Cities: {df['city'].unique().tolist()}")
        print(f"[LOAD DATASET] Rainy days: {df['is_rainy'].sum()}, Non-rainy: {(df['is_rainy'] == 0).sum()}")
        print(f"[LOAD DATASET] Features - Temp range: {df['temperature'].min():.1f} to {df['temperature'].max():.1f}")
        
        return df
        
    except Exception as e:
        print(f"[LOAD DATASET ERROR] Error loading dataset from database: {e}")
        import traceback
        traceback.print_exc()
        return pd.DataFrame()


def retrain_models_with_database_data():
    """
    Retrain ML models using data from the database
    
    Returns: (success: bool, message: str, metrics: dict or None)
    """
    try:
        from models.ml_models import EnsembleRainfallPredictor
        import os
        
        print("[RETRAIN] Loading data from database...")
        # Load data from database
        df = load_dataset_from_database()
        
        if df.empty:
            msg = "No data available for training. Please add cities and fetch historical data first."
            print(f"[RETRAIN ERROR] {msg}")
            return False, msg, None
        
        print(f"[RETRAIN] Loaded {len(df)} records from database")
        
        # Check if we have enough data
        if len(df) < 50:
            msg = f"Insufficient data for training (only {len(df)} records). Need at least 50 records."
            print(f"[RETRAIN WARNING] {msg}")
            return False, msg, None
        
        # Prepare features and target
        features = ['temperature', 'humidity', 'pressure', 'wind_speed']
        X = df[features].values
        y = df['is_rainy'].values
        
        print(f"[RETRAIN] Training with {len(df)} records")
        print(f"[RETRAIN] Rain samples: {sum(y)}, No-rain samples: {len(y) - sum(y)}")
        print(f"[RETRAIN] Data distribution: {sum(y)/len(y)*100:.1f}% rainy days")
        
        # Train models
        predictor = EnsembleRainfallPredictor()
        metrics = predictor.train_models(X, y)
        
        # Save models
        predictor.save_models("models/saved_models/")
        print(f"[RETRAIN] Models saved to models/saved_models/")
        
        message = f"Models retrained successfully with {len(df)} records.\n"
        message += "Metrics:\n"
        for model_name, model_metrics in metrics.items():
            message += f"  {model_name}: Accuracy={model_metrics['accuracy']:.3f}, "
            message += f"Precision={model_metrics['precision']:.3f}, "
            message += f"Recall={model_metrics['recall']:.3f}, "
            message += f"F1={model_metrics['f1_score']:.3f}\n"
        
        print(f"[RETRAIN] Successfully completed: {message[:100]}")
        return True, message, metrics
        
    except Exception as e:
        print(f"[RETRAIN ERROR] Error retraining models: {e}")
        import traceback
        traceback.print_exc()
        return False, f"Error: {str(e)}", None