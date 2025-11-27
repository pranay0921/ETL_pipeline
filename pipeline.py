# etl_pipeline.py
import pandas as pd
from sklearn.preprocessing import StandardScaler, LabelEncoder
import numpy as np

# ----------------------------
# STEP 1: EXTRACT
# ----------------------------
def extract_data(file_path):
    print("📥 Extracting data...")
    data = pd.read_csv(file_path)
    print("✅ Data extracted successfully!")
    return data

# ----------------------------
# STEP 2: TRANSFORM
# ----------------------------
def transform_data(df):
    print("🔄 Transforming data...")
    
    # Handle missing values
    df.fillna(df.mean(numeric_only=True), inplace=True)
    
    # Encode categorical columns
    label_encoders = {}
    for col in df.select_dtypes(include=['object']).columns:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col])
        label_encoders[col] = le
    
    # Scale numerical columns
    scaler = StandardScaler()
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    df[numeric_cols] = scaler.fit_transform(df[numeric_cols])
    
    print("✅ Data transformed successfully!")
    return df

# ----------------------------
# STEP 3: LOAD
# ----------------------------
def load_data(df, output_path):
    print("💾 Loading data to CSV...")
    df.to_csv(output_path, index=False)
    print(f"✅ Data saved to {output_path}")

# ----------------------------
# MAIN PIPELINE
# ----------------------------
def main():
    input_file = "data.csv"          # Input file path
    output_file = "processed_data.csv"  # Output file path

    data = extract_data(input_file)
    transformed_data = transform_data(data)
    load_data(transformed_data, output_file)
    print("🚀 ETL Pipeline Completed Successfully!")

if __name__ == "__main__":
    main()
