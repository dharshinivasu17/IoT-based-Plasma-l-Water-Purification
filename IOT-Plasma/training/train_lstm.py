import sys
import os

# Allow Python to find the models folder
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import torch
import torch.nn as nn
import pandas as pd
from sklearn.model_selection import train_test_split
from models.attention_lstm import AttentionLSTM


#  Load dataset
print("Loading cleaned dataset...")
df = pd.read_csv("../data/processed/cleaned_dataset.csv")

print("Dataset shape:", df.shape)


#  Separate features and target
X = df.drop("efficiency", axis=1).values
y = df["efficiency"].values


#  Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)


#  Convert to tensors
X_train = torch.tensor(X_train, dtype=torch.float32)
y_train = torch.tensor(y_train, dtype=torch.float32).view(-1, 1)

X_test = torch.tensor(X_test, dtype=torch.float32)
y_test = torch.tensor(y_test, dtype=torch.float32).view(-1, 1)


#  LSTM input shape → (batch, time_steps, features)
X_train = X_train.unsqueeze(1)
X_test = X_test.unsqueeze(1)


#  Model parameters
input_size = X_train.shape[2]
hidden_size = 64
output_size = 1


#  Initialize model
model = AttentionLSTM(input_size, hidden_size, output_size)


#  Loss + optimizer
criterion = nn.MSELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

epochs = 20


print("🚀 Training Started...\n")


#  Training loop
for epoch in range(epochs):

    model.train()

    optimizer.zero_grad()

    outputs = model(X_train)

    loss = criterion(outputs, y_train)

    loss.backward()

    optimizer.step()

    print(f"Epoch {epoch+1}/{epochs}  Loss: {loss.item():.4f}")


#  Evaluation (NEW ADD)
model.eval()

with torch.no_grad():
    test_outputs = model(X_test)
    test_loss = criterion(test_outputs, y_test)

print(f"\n📊 Test Loss: {test_loss.item():.4f}")


#  Save model
os.makedirs("../results", exist_ok=True)
torch.save(model.state_dict(), "../results/lstm_model.pth")


print("\n✅ Model training completed!")
print("📁 Model saved to results/lstm_model.pth")


#  Sample Prediction (VERY IMPORTANT)
print("\n🔍 Testing Sample Prediction...")

sample = X_test[0].unsqueeze(0)  # shape (1, 1, features)
prediction = model(sample)

print("Predicted Efficiency:", prediction.item())
print("Actual Efficiency:", y_test[0].item())