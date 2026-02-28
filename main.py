from src.components.data_ingestion import DataIngestion
from src.components.data_validation import ValidationData
from src.components.data_transformation import DataTransformation
from src.components.model_trainer import ModelTrainer

ingestion = DataIngestion()
ingestion.upload_csv_to_mongo("data/raw/lung_disease.csv")
validation = ValidationData()
validation.run_validation()
transformation = DataTransformation()
X_train_transformed, X_test_transformed, y_train, y_test = transformation.run_data_transformation()
trainer = ModelTrainer()
trainer.model_trainer(X_train_transformed,X_test_transformed,y_train,y_test)