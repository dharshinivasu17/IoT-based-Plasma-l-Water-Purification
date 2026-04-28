import pandas as pd
from sklearn.preprocessing import MinMaxScaler
import joblib

def clean_and_save(input_path, output_path):
    df = pd.read_csv(input_path)

    print("Original shape:", df.shape)
    print("Columns:", df.columns)

    # ✅ Remove missing values
    df = df.dropna()

    # ✅ Remove duplicates
    df = df.drop_duplicates()

    print("After cleaning:", df.shape)

    # 🔥 Separate features and target
    X = df.drop("efficiency", axis=1)
    y = df["efficiency"]

    # ✅ Normalize ONLY input features
    scaler = MinMaxScaler()
    X_scaled = scaler.fit_transform(X)

    # Convert back to DataFrame
    X_scaled_df = pd.DataFrame(X_scaled, columns=X.columns)

    # 🔥 Scale efficiency properly
    y = y.values.reshape(-1, 1)

    y_scaler = MinMaxScaler()
    y_scaled = y_scaler.fit_transform(y)

    # Add efficiency back
    X_scaled_df["efficiency"] = y_scaled

    # ✅ Save cleaned dataset
    X_scaled_df.to_csv(output_path, index=False)

    # ✅ Save scalers
    joblib.dump(scaler, "../models/scaler.pkl")
    joblib.dump(y_scaler, "../models/y_scaler.pkl")

    print("✅ Cleaned dataset saved in processed folder!")


# RUN
if __name__ == "__main__":
    clean_and_save(
        "../data/raw/wastewater_dataset.csv",
        "../data/processed/cleaned_dataset.csv"
    )