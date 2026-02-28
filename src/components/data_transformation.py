import pandas as pd
import os 
import sys 
from src.exception.custom_exception import CustomException
from src.logger.logging import logger

from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split

import joblib

from pymongo import MongoClient
from dotenv import load_dotenv


load_dotenv()



class DataTransformation:
    def __init__(self):
        self.mongo_uri = os.getenv("MONGO_URI")
        self.db_name = os.getenv("DB_NAME")
        self.collection_name = os.getenv("COLLECTION_NAME")

    def fetch_data(self):
        try:
            client = MongoClient(self.mongo_uri)
            collection = client[self.db_name][self.collection_name]
            data = list(collection.find({},{"_id":0}))
            return pd.DataFrame(data)
        except Exception as e:
            raise CustomException(e, sys)
        
    def get_preprocessor(self, numeric_columns, categorical_columns):
        try:
            numeric_pipeline = Pipeline(steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler",StandardScaler())
            ])

            categorical_pipeline = Pipeline(steps=[
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("onehot",OneHotEncoder(handle_unknown="ignore"))
            ])

            preprocessor = ColumnTransformer(
                transformers=[
                    ("num", numeric_pipeline, numeric_columns),
                    ("cat", categorical_pipeline, categorical_columns)
                ]
            )

            return preprocessor
        except Exception as e:
            raise CustomException(e, sys)
        
        
    def data_transformation(self, df):
        try:
            
            logger.info("Renaming columns")
            df.rename(columns ={
                "FEC1":"FEV1",
                "AGE": "Age"
            }, inplace = True)
            
            logger.info("Calculating and adding FEV1/FVC ratio")
            df['FEV1_FVC'] = df['FEV1']/df['FVC'].replace(0, None)


            y = df['Risk'].map({"T":1, "F":0})
            X = df.drop(columns = ['Patient','Risk'])

            numeric_columns = []
            categorical_columns = []
            binary_columns = []


            logger.info("Identifying and segregating numerical and categorical columns")
            for col in X.columns:
                if X[col].dtype == "object":
                    if len(X[col].unique()) == 2:
                        binary_columns.append(col)
                    else:
                        categorical_columns.append(col)
                else:
                    numeric_columns.append(col)
            

            logger.info("Mapping Binary Columns")
            for col in binary_columns:
                X[col] = X[col].map({"T":1, "F":0})

            logger.info("Splitting the dataframe into train and test objects")
            X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42)


            logger.info("Capping Outliers")
            for col in numeric_columns:
                if col != "Age":
                    Q1 = X_train[col].quantile(0.25)
                    Q3 = X_train[col].quantile(0.75)
                    IQR = Q3 - Q1

                    lower = Q1 - 1.5 * IQR
                    upper = Q3 + 1.5 * IQR

                    X_train[col] = X_train[col].clip(lower, upper)
                    X_test[col] = X_test[col].clip(lower, upper)

            logger.info("Preparing preprocessor object")
            preprocessor = self.get_preprocessor(numeric_columns, categorical_columns)

            logger.info("Transforming the data")
            X_train_transformed = preprocessor.fit_transform(X_train)
            X_test_transformed = preprocessor.transform(X_test)

            logger.info("Saving Preprocessor object")
            joblib.dump(preprocessor, "artifacts/preprocessor.pkl")

            return X_train_transformed, X_test_transformed, y_train, y_test

        except Exception as e:
            raise CustomException(e, sys)
    
    def run_data_transformation(self):
        try:
            df = self.fetch_data()
            X_train_transformed, X_test_transformed, y_train, y_test = self.data_transformation(df)
            logger.info("Completed Data Transformation")
            return X_train_transformed, X_test_transformed, y_train, y_test
        except Exception as e:
            raise CustomException(e, sys)