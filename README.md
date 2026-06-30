# 🌧️ Rainfall Prediction and Weather Analytics System

> A full-stack machine learning application that predicts rainfall using ensemble learning techniques and provides an interactive dashboard for weather analytics, historical predictions, and report generation.

---

## 📌 Overview

Rainfall forecasting plays a critical role in agriculture, disaster management, transportation, and urban planning. This project leverages Machine Learning algorithms to analyze meteorological parameters and predict the likelihood of rainfall through a web-based application.

The system combines multiple classification models using an ensemble approach to improve prediction reliability while providing visualization, reporting, and historical prediction management.

---

## ✨ Key Features

- 🌧️ Rainfall prediction using Machine Learning
- 🤖 Ensemble Learning with multiple ML models
- 📊 Interactive analytics dashboard
- 📈 Weather parameter visualization
- 🗂 Prediction history management
- 📄 PDF report generation
- 📁 CSV export functionality
- 👤 User authentication and session management
- 🏙 Multi-city prediction support
- 💾 MySQL database integration

---

## 🏗️ System Architecture

```
             User
               │
               ▼
      Flask Web Application
               │
      ┌────────┴────────┐
      ▼                 ▼
 Prediction Engine   Dashboard
      │                 │
      ▼                 ▼
 Ensemble ML Models   MySQL Database
      │
      ▼
Prediction Result
      │
      ▼
 PDF Report / CSV Export
```

---

## 🧠 Machine Learning Pipeline

```
Historical Weather Dataset
            │
            ▼
Data Cleaning & Preprocessing
            │
            ▼
Feature Engineering
            │
            ▼
Train-Test Split
            │
            ▼
Multiple ML Models
 │
 ├── Logistic Regression
 ├── Random Forest
 ├── Gradient Boosting
 └── XGBoost
            │
            ▼
Weighted Ensemble Prediction
            │
            ▼
Rainfall Prediction
```

---

## 🤖 Machine Learning Models

The application combines predictions from multiple classification algorithms:

- Logistic Regression
- Random Forest Classifier
- Gradient Boosting Classifier
- XGBoost Classifier

The final prediction is generated using a weighted ensemble approach to improve overall prediction performance.

---

## 📊 Input Parameters

The prediction model uses weather attributes including:

- Temperature
- Humidity
- Atmospheric Pressure
- Wind Speed

These parameters are processed to determine the probability of rainfall.

---

## 📂 Project Structure

```
Rainfall-Prediction/
│
├── app.py
├── Config.py
├── requirements.txt
├── schema.sql
│
├── database/
│   ├── db_Config.py
│
├── models/
│   ├── ml_models.py
│   ├── saved_models/
│
├── utils/
│   ├── report_generator.py
│   ├── data_exporter.py
│
├── templates/
├── static/
│
└── datasets/
```

---

## 🛠 Tech Stack

| Layer | Technology |
|---------|------------|
| Language | Python |
| Backend | Flask |
| Machine Learning | Scikit-learn, XGBoost |
| Database | MySQL |
| Data Processing | Pandas, NumPy |
| Visualization | Plotly |
| Reports | ReportLab |
| Model Serialization | Joblib |
| Frontend | HTML, CSS, JavaScript |

---

## ⚙ Installation

### Clone Repository

```bash
git clone <repository-url>
cd Rainfall-Prediction
```

### Install Dependencies

```bash
pip install -r requirements.txt
```

### Configure Database

- Create a MySQL database.
- Import the `schema.sql` file.
- Update database credentials in `Config.py` or environment variables.

### Run the Application

```bash
python app.py
```

The application will start on:

```
http://localhost:5000
```

---

## 📈 Application Modules

- User Authentication
- Rainfall Prediction
- Prediction History
- Weather Dashboard
- PDF Report Generation
- CSV Export
- Database Management
- Model Evaluation

---

## 📊 Model Evaluation

The application evaluates model performance using:

- Accuracy
- Precision
- Recall
- F1 Score

These metrics help compare different machine learning models before ensemble prediction.

---

## 🔮 Future Enhancements

- Real-time weather API integration
- Deep Learning models (LSTM)
- Weather forecasting for multiple days
- Interactive weather maps
- Mobile application
- Cloud deployment
- AI chatbot for weather insights

---

## 👩‍💻 Author

**Sayali Yadav**

Computer Engineering Student

Passionate about Machine Learning, Artificial Intelligence, Full Stack Development, and Software Engineering.

---
