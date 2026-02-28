import pandas as pd
import os 
import sys 
from src.exception.custom_exception import CustomException
from src.logger.logging import logger
import joblib


class PredictionPipeline:
    def __init__(self):
        try:
            self.preprocessor_path = os.path.join("artifacts", "preprocessor.pkl")
            self.model_path = os.path.join("artifacts", "best_model.pkl")

            self.model = joblib.load(self.model_path)
            self.preprocessor = joblib.load(self.preprocessor_path) 
        except Exception as e:
            raise CustomException(e, sys)
        

    def predict(self, df: pd.DataFrame):
        try:
            transformed_data = self.preprocessor.transform(df)
            predicted = self.model.predict(transformed_data)
            probability = self.model.predict_proba(transformed_data)[:,1]

            return predicted, probability 
        except Exception as e:
            raise CustomException(e, sys)