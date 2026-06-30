CREATE DATABASE IF NOT EXISTS rainfall_prediction;
USE rainfall_prediction;

-- Cities table
CREATE TABLE IF NOT EXISTS cities (
    id INT PRIMARY KEY AUTO_INCREMENT,
    city_name VARCHAR(100) UNIQUE NOT NULL,
    state VARCHAR(100),
    latitude DECIMAL(10, 8),
    longitude DECIMAL(11, 8),
    avg_annual_rainfall DECIMAL(10, 2),
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- Historical weather data
CREATE TABLE IF NOT EXISTS historical_weather (
    id INT PRIMARY KEY AUTO_INCREMENT,
    city_id INT,
    date DATE,
    temperature DECIMAL(5, 2),
    humidity DECIMAL(5, 2),
    pressure DECIMAL(7, 2),
    wind_speed DECIMAL(5, 2),
    rainfall DECIMAL(10, 2),
    is_rainy BOOLEAN,
    FOREIGN KEY (city_id) REFERENCES cities(id) ON DELETE CASCADE,
    INDEX idx_city_date (city_id, date)
);

-- Prediction requests
CREATE TABLE IF NOT EXISTS prediction_requests (
    id INT PRIMARY KEY AUTO_INCREMENT,
    city_id INT,
    user_ip VARCHAR(45),
    temperature DECIMAL(5, 2),
    humidity DECIMAL(5, 2),
    pressure DECIMAL(7, 2),
    wind_speed DECIMAL(5, 2),
    predicted_probability DECIMAL(5, 4),
    predicted_class BOOLEAN,
    confidence_score DECIMAL(5, 4),
    ensemble_score DECIMAL(5, 4),
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (city_id) REFERENCES cities(id) ON DELETE CASCADE
);

-- Model predictions breakdown
CREATE TABLE IF NOT EXISTS model_predictions (
    id INT PRIMARY KEY AUTO_INCREMENT,
    prediction_request_id INT,
    model_name VARCHAR(50),
    prediction_probability DECIMAL(5, 4),
    prediction_class BOOLEAN,
    confidence DECIMAL(5, 4),
    FOREIGN KEY (prediction_request_id) REFERENCES prediction_requests(id) ON DELETE CASCADE
);

-- Admin users
CREATE TABLE IF NOT EXISTS admin_users (
    id INT PRIMARY KEY AUTO_INCREMENT,
    username VARCHAR(50) UNIQUE NOT NULL,
    password_hash VARCHAR(255) NOT NULL,
    email VARCHAR(100),
    role VARCHAR(50),
    last_login TIMESTAMP,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- Activity logs
CREATE TABLE IF NOT EXISTS activity_logs (
    id INT PRIMARY KEY AUTO_INCREMENT,
    admin_id INT,
    action VARCHAR(255) NOT NULL,
    entity VARCHAR(50),
    details TEXT,
    ip_address VARCHAR(45),
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (admin_id) REFERENCES admin_users(id)
);

-- Model performance metrics
CREATE TABLE IF NOT EXISTS model_metrics (
    id INT PRIMARY KEY AUTO_INCREMENT,
    model_name VARCHAR(50),
    accuracy DECIMAL(5, 4),
    model_precision DECIMAL(5, 4),
    recall DECIMAL(5, 4),
    f1_score DECIMAL(5, 4),
    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP
);

-- Insert sample cities
INSERT IGNORE INTO cities (city_name, state, latitude, longitude, avg_annual_rainfall) VALUES
('Mumbai', 'Maharashtra', 19.0760, 72.8777, 2422),
('Delhi', 'Delhi', 28.6139, 77.2090, 797),
('Bangalore', 'Karnataka', 12.9716, 77.5946, 970),
('Chennai', 'Tamil Nadu', 13.0827, 80.2707, 1400),
('Kolkata', 'West Bengal', 22.5726, 88.3639, 1582),
('Hyderabad', 'Telangana', 17.3850, 78.4867, 812),
('Pune', 'Maharashtra', 18.5204, 73.8567, 722),
('Ahmedabad', 'Gujarat', 23.0225, 72.5714, 782),
('Jaipur', 'Rajasthan', 26.9124, 75.7873, 650),
('Lucknow', 'Uttar Pradesh', 26.8467, 80.9462, 1010);

-- Insert default admin user (password: admin123)
INSERT IGNORE INTO admin_users (username, password_hash, email, role) VALUES
('admin', 'pbkdf2:sha256:260000$xyz123$8a9b7c6d5e4f3a2b1c0d9e8f7a6b5c4d3e2f1a0b9c8d7e6f5a4b3c2d1e0f', 'admin@rainfall.com', 'super_admin');

-- Insert sample model metrics
INSERT IGNORE INTO model_metrics (model_name, accuracy, model_precision, recall, f1_score) VALUES
('Logistic Regression', 0.8245, 0.8123, 0.7987, 0.8054),
('Random Forest', 0.8765, 0.8654, 0.8543, 0.8598),
('Gradient Boosting', 0.8923, 0.8845, 0.8765, 0.8805),
('XGBoost', 0.9142, 0.9012, 0.8954, 0.8983);