from pymongo import MongoClient
import os
from dotenv import load_dotenv

load_dotenv()

client = MongoClient(os.getenv("MONGO_URI"))
print(client.list_database_names())
db = client["pft_db"]
collection = db["pft_data"]

print(collection.find_one())
