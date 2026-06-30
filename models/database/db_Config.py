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
    db = get_db()
    cursor = db.cursor()
    
    # Read and execute schema.sql
    with open('database/schema.sql', 'r') as f:
        sql_commands = f.read().split(';')
        for command in sql_commands:
            if command.strip():
                cursor.execute(command)
    
    db.commit()
    cursor.close()

def get_cities():
    """Get all Indian cities from database"""
    db = get_db()
    cursor = db.cursor()
    cursor.execute("SELECT * FROM cities ORDER BY city_name")
    return cursor.fetchall()

def save_prediction(data):
    """Save prediction request and results to database"""
    db = get_db()
    cursor = db.cursor()
    
    # Insert prediction request
    query = """
    INSERT INTO prediction_requests 
    (city_id, user_ip, temperature, humidity, pressure, wind_speed, 
     predicted_probability, predicted_class, confidence_score, ensemble_score)
    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
    """
    
    cursor.execute(query, (
        data['city_id'],
        data['user_ip'],
        data['temperature'],
        data['humidity'],
        data['pressure'],
        data['wind_speed'],
        data['predicted_probability'],
        data['predicted_class'],
        data['confidence_score'],
        data['ensemble_score']
    ))
    
    prediction_id = cursor.lastrowid
    
    # Insert individual model predictions
    for model_name, model_data in data['model_predictions'].items():
        query = """
        INSERT INTO model_predictions 
        (prediction_request_id, model_name, prediction_probability, 
         prediction_class, confidence)
        VALUES (%s, %s, %s, %s, %s)
        """
        cursor.execute(query, (
            prediction_id,
            model_name,
            model_data['probability'],
            model_data['prediction'],
            data['confidence_score']
        ))
    
    db.commit()
    return prediction_id

def get_prediction_history(city_id=None, days=30):
    """Get prediction history for analytics"""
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
    return cursor.fetchall()