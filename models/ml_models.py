import numpy as np
import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import xgboost as xgb
import os
import warnings

# Suppress sklearn feature names warning
warnings.filterwarnings('ignore', message='.*feature names.*')


class EnsembleRainfallPredictor:

    def __init__(self):
        self.logistic_model = None
        self.random_forest_model = None
        self.gradient_boosting_model = None
        self.xgboost_model = None

        self.scaler = StandardScaler()

        self.model_weights = {
            "logistic_regression": 0.2,
            "random_forest": 0.3,
            "gradient_boosting": 0.3,
            "xgboost": 0.2
        }

    def train_models(self, X, y):
        """Train all ML models"""

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )

        # Scale features
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)

        # Logistic Regression
        self.logistic_model = LogisticRegression(max_iter=1000, random_state=42)
        self.logistic_model.fit(X_train_scaled, y_train)

        # Random Forest
        self.random_forest_model = RandomForestClassifier(
            n_estimators=100,
            max_depth=10,
            random_state=42,
            n_jobs=-1
        )
        self.random_forest_model.fit(X_train, y_train)

        # Gradient Boosting
        self.gradient_boosting_model = GradientBoostingClassifier(
            n_estimators=100,
            random_state=42
        )
        self.gradient_boosting_model.fit(X_train, y_train)

        # XGBoost
        self.xgboost_model = xgb.XGBClassifier(
            n_estimators=100,
            max_depth=5,
            learning_rate=0.1,
            random_state=42,
            n_jobs=-1,
            eval_metric="logloss"
        )
        self.xgboost_model.fit(X_train, y_train)

        metrics = self.evaluate_models(X_test_scaled, X_test, y_test)

        return metrics

    def predict_ensemble(self, features):
        # Handle both list and array inputs
        if isinstance(features, list):
            features_array = np.array(features).reshape(1, -1)
        else:
            features_array = np.array(features).reshape(1, -1)
        
        # Scale for logistic regression only
        features_scaled = self.scaler.transform(features_array)

        predictions = {}
        probabilities = {}

        # Logistic Regression (requires scaling)
        if self.logistic_model is not None:
            prob = self.logistic_model.predict_proba(features_scaled)[0][1]
            predictions["logistic_regression"] = bool(prob > 0.5)
            probabilities["logistic_regression"] = float(prob)

        # Random Forest (no scaling needed)
        if self.random_forest_model is not None:
            prob = self.random_forest_model.predict_proba(features_array)[0][1]
            predictions["random_forest"] = bool(prob > 0.5)
            probabilities["random_forest"] = float(prob)

        # Gradient Boosting (no scaling needed)
        if self.gradient_boosting_model is not None:
            prob = self.gradient_boosting_model.predict_proba(features_array)[0][1]
            predictions["gradient_boosting"] = bool(prob > 0.5)
            probabilities["gradient_boosting"] = float(prob)

        # XGBoost (no scaling needed)
        if self.xgboost_model is not None:
            prob = self.xgboost_model.predict_proba(features_array)[0][1]
            predictions["xgboost"] = bool(prob > 0.5)
            probabilities["xgboost"] = float(prob)

        # Ensemble probability
        ensemble_probability = 0

        for model, weight in self.model_weights.items():
            if model in probabilities:
                ensemble_probability += probabilities[model] * weight

        # Confidence score
        if probabilities:
            model_agreement = np.std(list(probabilities.values()))
            confidence_score = 1 - model_agreement
        else:
            confidence_score = 0

        final_prediction = ensemble_probability >= 0.5

        # Convert all numpy types to Python native types for JSON serialization
        model_predictions_converted = {}
        for model_name, pred in predictions.items():
            model_predictions_converted[model_name] = bool(pred)

        return {
            "final_prediction": bool(final_prediction),
            "ensemble_probability": float(ensemble_probability),
            "confidence_score": float(confidence_score),
            "model_predictions": model_predictions_converted,
            "model_probabilities": probabilities,
            "feature_importance": self.get_feature_importance()
        }

    def get_feature_importance(self):

        if self.random_forest_model:
            feature_names = ["Temperature", "Humidity", "Pressure", "Wind Speed"]
            importance = self.random_forest_model.feature_importances_

            return {
                name: float(val)
                for name, val in zip(feature_names, importance)
            }

        return {"Temperature": 0.25, "Humidity": 0.25, "Pressure": 0.25, "Wind Speed": 0.25}

    def evaluate_models(self, X_test_scaled, X_test, y_test):

        models = {
            "Logistic Regression": self.logistic_model,
            "Random Forest": self.random_forest_model,
            "Gradient Boosting": self.gradient_boosting_model,
            "XGBoost": self.xgboost_model
        }

        metrics = {}

        for name, model in models.items():

            if name == "Logistic Regression":
                y_pred = model.predict(X_test_scaled)
            else:
                y_pred = model.predict(X_test)

            metrics[name] = {
                "accuracy": accuracy_score(y_test, y_pred),
                "precision": precision_score(y_test, y_pred, zero_division=0),
                "recall": recall_score(y_test, y_pred, zero_division=0),
                "f1_score": f1_score(y_test, y_pred, zero_division=0)
            }

        return metrics

    def save_models(self, path=None):
        if path is None:
            # Use absolute path relative to this file
            path = os.path.join(
                os.path.dirname(os.path.abspath(__file__)),
                "saved_models"
            )

        os.makedirs(path, exist_ok=True)

        joblib.dump(self.logistic_model, os.path.join(path, "logistic_model.pkl"))
        joblib.dump(self.random_forest_model, os.path.join(path, "random_forest_model.pkl"))
        joblib.dump(self.gradient_boosting_model, os.path.join(path, "gradient_boosting_model.pkl"))
        joblib.dump(self.xgboost_model, os.path.join(path, "xgboost_model.pkl"))
        joblib.dump(self.scaler, os.path.join(path, "scaler.pkl"))

    def load_models(self, path=None):
        if path is None:
            # Use absolute path relative to this file
            path = os.path.join(
                os.path.dirname(os.path.abspath(__file__)),
                "saved_models"
            )
        
        try:
            self.logistic_model = joblib.load(os.path.join(path, "logistic_model.pkl"))
            self.random_forest_model = joblib.load(os.path.join(path, "random_forest_model.pkl"))
            self.gradient_boosting_model = joblib.load(os.path.join(path, "gradient_boosting_model.pkl"))
            self.xgboost_model = joblib.load(os.path.join(path, "xgboost_model.pkl"))
            self.scaler = joblib.load(os.path.join(path, "scaler.pkl"))
            return True
        except Exception as e:
            print("Error loading models:", e)
            return False

    def print_model_parameters(self):
        """Print all model parameters, weights, and statistics"""
        
        print("\n" + "="*70)
        print("MODEL PARAMETERS AND VALUES")
        print("="*70)
        
        # Scaler parameters (Mean & Std Dev)
        print("\n SCALER - Mean & Standard Deviation:")
        print(f"  Mean values: {self.scaler.mean_}")
        print(f"  Std Dev: {self.scaler.scale_}")
        
        # Ensemble weights
        print("\n  ENSEMBLE WEIGHTS:")
        for model, weight in self.model_weights.items():
            print(f"  {model}: {weight}")
        
        # Logistic Regression bias and coefficients
        if self.logistic_model:
            print("\n LOGISTIC REGRESSION:")
            print(f"  Bias (Intercept): {self.logistic_model.intercept_[0]:.6f}")
            print(f"  Coefficients: {self.logistic_model.coef_[0]}")
        
        # Tree models feature importances
        if self.random_forest_model:
            print("\n RANDOM FOREST - Feature Importance:")
            feature_names = ["Temperature", "Humidity", "Pressure", "Wind Speed"]
            for name, imp in zip(feature_names, self.random_forest_model.feature_importances_):
                print(f"  {name}: {imp:.6f}")
        
        if self.gradient_boosting_model:
            print("\n GRADIENT BOOSTING - Feature Importance:")
            feature_names = ["Temperature", "Humidity", "Pressure", "Wind Speed"]
            for name, imp in zip(feature_names, self.gradient_boosting_model.feature_importances_):
                print(f"  {name}: {imp:.6f}")
        
        if self.xgboost_model:
            print("\n XGBOOST - Feature Importance:")
            feature_names = ["Temperature", "Humidity", "Pressure", "Wind Speed"]
            for name, imp in zip(feature_names, self.xgboost_model.feature_importances_):
                print(f"  {name}: {imp:.6f}")
        
        print("\n" + "="*70)
       
       



if __name__ == "__main__":
    print("Loading trained models...")
    predictor = EnsembleRainfallPredictor()
    
    if predictor.load_models():
        print(" Models loaded successfully!")
        predictor.print_model_parameters()
    else:
        print(" No saved models found. Train models first using train_models.py")
        print("\nEnsemble model weights:")
        for model, weight in predictor.model_weights.items():
            print(f"  {model}: {weight}")
    def print_model_parameters(self):
        """Print all model parameters, weights, and statistics"""
        
        print("\n" + "="*60)
        print("MODEL PARAMETERS AND VALUES")
        print("="*60)
        
        # Scaler parameters (Mean & Std Dev)
        print("\n SCALER - Mean & Standard Deviation:")
        print(f"  Mean values: {self.scaler.mean_}")
        print(f"  Std Dev: {self.scaler.scale_}")
        
        # Ensemble weights
        print("\n  ENSEMBLE WEIGHTS:")
        for model, weight in self.model_weights.items():
            print(f"  {model}: {weight}")
        
        # Logistic Regression bias and coefficients
        print("\n LOGISTIC REGRESSION:")
        print(f"  Bias (Intercept): {self.logistic_model.intercept_[0]:.6f}")
        print(f"  Coefficients: {self.logistic_model.coef_[0]}")
        
        # Tree models feature importances
        print("\n RANDOM FOREST - Feature Importance:")
        feature_names = ["Temperature", "Humidity", "Pressure", "Wind Speed"]
        for name, imp in zip(feature_names, self.random_forest_model.feature_importances_):
            print(f"  {name}: {imp:.6f}")
        
        print("\n GRADIENT BOOSTING - Feature Importance:")
        for name, imp in zip(feature_names, self.gradient_boosting_model.feature_importances_):
            print(f"  {name}: {imp:.6f}")
        
        print("\n XGBOOST - Feature Importance:")
        for name, imp in zip(feature_names, self.xgboost_model.feature_importances_):
            print(f"  {name}: {imp:.6f}")
        
        print("\n" + "="*60)

      

