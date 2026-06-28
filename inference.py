import pandas as pd
import joblib

# Load Saved Model
model = joblib.load("RandomForest_Model.joblib")

print("Model Loaded Successfully!")

# Load Input Data
data = pd.read_csv("Tetuan_Features.csv")

# Clean column names
data.columns = data.columns.str.replace(r"\s+", " ", regex=True).str.strip()

# Prepare Features
target_columns = ["Target_Zone1","Target_Zone2","Target_Zone3"]

feature_columns = [col for col in data.columns if col not in target_columns + ["DateTime", "Day_of_Week"]]

X = data[feature_columns]

# Make Predictions
predictions = model.predict(X)

prediction_df = pd.DataFrame(predictions,
                             columns=["Predicted_Zone1","Predicted_Zone2","Predicted_Zone3"])

# Save Predictions
prediction_df.to_csv("Inference_Predictions.csv", index=False)

print("Predictions Generated Successfully!")

print(prediction_df.head())