import pandas as pd
import os 
import sys 
from src.exception.custom_exception import CustomException
from src.logger.logging import logger

from pymongo import MongoClient
from dotenv import load_dotenv

load_dotenv()


class DataIngestion:
    def __init__(self):
        self.mongo_uri = os.getenv("MONGO_URI")
        self.db_name = os.getenv("DB_NAME")
        self.collection_name = os.getenv("COLLECTION_NAME")

    def upload_csv_to_mongo(self,file_path):
        try:
            logger.info("Connecting to database")
            client = MongoClient(self.mongo_uri)
            collection = client[self.db_name][self.collection_name]

            logger.info("Clearing existing data")
            collection.delete_many({})

            df = pd.read_csv(file_path)
            logger.info(f"Colleted dataframe of shape {df.shape}")

            records = df.to_dict(orient="records")
            logger.info("Converting dataframe records")

            collection.insert_many(records)
            logger.info("Data uploaded to mongo successfully")


        except Exception as e:
            raise CustomException(e, sys)
