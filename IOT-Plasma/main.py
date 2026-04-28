from fastapi import FastAPI
import torch
import numpy as np
import joblib

from models.attention_lstm import AttentionLSTM
from stable_baselines3 import PPO

app = FastAPI()

# Load scalers
scaler = joblib.load("models/scaler.pkl")
y_scaler = joblib.load("models/y_scaler.pkl")

# Load LSTM
model = AttentionLSTM(input_size=9, hidden_size=64, output_size=1)
model.load_state_dict(torch.load("results/lstm_model.pth"))
model.eval()

# Load PPO
ppo_model = PPO.load("results/ppo_model")


@app.get("/")
def home():
    return {"message": "Wastewater AI System Running 🚀"}


@app.post("/predict")
def predict(data: list):

    if len(data) != 9:
        return {"error": "Input must have 9 values"}

    input_data = np.array(data).reshape(1, -1)

    # Scale input
    input_scaled = scaler.transform(input_data)

    # LSTM
    input_tensor = torch.tensor(input_scaled, dtype=torch.float32).unsqueeze(1)

    with torch.no_grad():
        eff_scaled = model(input_tensor).item()

    # Convert back to real value
    efficiency = y_scaler.inverse_transform([[eff_scaled]])[0][0]

    # PPO
    action, _ = ppo_model.predict(input_scaled[0])

    return {
        "predicted_efficiency": float(efficiency),
        "recommended_action": int(action)
    }