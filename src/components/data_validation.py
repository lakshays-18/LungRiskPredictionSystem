import pandas as pd 
import os, sys 
from src.logger.logging import logger
from src.exception.custom_exception import CustomException 

from pymongo import MongoClient 
from dotenv import load_dotenv 


load_dotenv()


class ValidationData:
    REQUIRED_COLUMNS = ["age",
        "fec1",
        "fvc",
        "smoke",
        "risk"
    ]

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
            raise CustomException(e,sys)
    
    def validate_schema(self,df):
        try:
            logger.info("Validating Schema...")
            missing_columns = [col for col in self.REQUIRED_COLUMNS if col.lower() not in [c.lower() for c in df.columns]]
            if missing_columns:
                raise Exception(f"Missing Columns Encounter: {missing_columns}")
            logger.info("Schema Validation Passed")
            return True
            
        except Exception as e:
            raise CustomException(e,sys)
        
    
        
    def run_validation(self):
        try:
            df = self.fetch_data()
            logger.info(f"Fetch dataframe from database {df.shape}")

            self.validate_schema(df)

            logger.info("All validation check passed")
            return True

        except Exception as e:
            raise CustomException(e,sys)

