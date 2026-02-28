import pandas as pd
import os 
import sys 
from src.exception.custom_exception import CustomException
from src.logger.logging import logger

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, classification_report, roc_auc_score
from xgboost import XGBClassifier
from catboost import CatBoostClassifier
import mlflow
import mlflow.sklearn


import joblib

class ModelTrainer:
    def __init__(self):
        os.makedirs("artifacts", exist_ok=True)
        self.model_path = os.path.join("artifacts", "best_model.pkl")
        self.report_path = os.path.join("artifacts", "report.txt")

    def model_trainer(self, X_train, X_test, y_train, y_test):
        try:
            logger.info("Initiating Model Training")

            mlflow.set_tracking_uri("file:./mlruns")
            mlflow.set_experiment("Respiratory_Risk_Prediction")

            models = {
                "LogisticRegression": LogisticRegression(class_weight="balanced"),
                "RandomForest": RandomForestClassifier(class_weight="balanced"),
                "XgBoost": XGBClassifier(
                    n_estimators=200,
                    learning_rate=0.05,
                    max_depth=4,
                    random_state=42,
                    eval_metric="logloss"
                ),
                "CatBoost": CatBoostClassifier(
                    iterations=300,
                    learning_rate=0.05,
                    depth=4,
                    verbose=0,
                    random_state=42
                )
            }

            best_model = None
            best_score = 0

            for name, model in models.items():
                logger.info(f"Training {name}")

                with mlflow.start_run(run_name=name):

                    model.fit(X_train, y_train)

                    y_pred = model.predict(X_test)
                    y_proba = model.predict_proba(X_test)[:, 1]

                    roc_score = roc_auc_score(y_test, y_proba)

                    mlflow.log_param("model_name", name)
                    mlflow.log_metric("roc_auc", roc_score)
                    mlflow.sklearn.log_model(model, name)

                with open(self.report_path, "a") as file:
                    file.write(f"\nModel - {name}\n")
                    file.write(classification_report(y_test, y_pred))
                    file.write(f"\nROC-AUC Score - {roc_score}\n")
                    file.write("\n" + "-"*60 + "\n")

                if roc_score > best_score:
                    best_score = roc_score
                    best_model = model

            joblib.dump(best_model, self.model_path)
            logger.info("Best model saved successfully!")

        except Exception as e:
            raise CustomException(e, sys)