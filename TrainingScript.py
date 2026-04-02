import torch
import torch.nn as nn
import torch.optim as optim
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
import joblib  # ✅ FIXED

# Device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# =========================
# LOAD DATA
# =========================
df = pd.read_csv("enemy_leveling_dataset.csv")

X = df.drop("skill_class", axis=1).values
y = df["skill_class"].values

# =========================
# NORMALIZE
# =========================
scaler = StandardScaler()
X = scaler.fit_transform(X)

# ✅ SAVE SCALER
joblib.dump(scaler, "scaler.pkl")

# =========================
# TRAIN TEST SPLIT
# =========================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Convert to tensors
X_train = torch.FloatTensor(X_train).to(device)
X_test = torch.FloatTensor(X_test).to(device)
y_train = torch.LongTensor(y_train).to(device)
y_test = torch.LongTensor(y_test).to(device)

train_dataset = TensorDataset(X_train, y_train)
train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)

# =========================
# MODEL
# =========================
class SkillNet(nn.Module):
    def __init__(self):
        super(SkillNet, self).__init__()
        self.fc1 = nn.Linear(6, 32)
        self.fc2 = nn.Linear(32, 16)
        self.fc3 = nn.Linear(16, 3)
        self.relu = nn.ReLU()

    def forward(self, x):
        x = self.relu(self.fc1(x))
        x = self.relu(self.fc2(x))
        x = self.fc3(x)
        return x

model = SkillNet().to(device)

# =========================
# LOSS & OPTIMIZER
# =========================
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

# =========================
# TRAINING
# =========================
epochs = 50

for epoch in range(epochs):
    model.train()
    running_loss = 0.0

    for inputs, labels in train_loader:
        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item()

    print(f"Epoch [{epoch+1}/{epochs}], Loss: {running_loss:.4f}")

# =========================
# EVALUATION
# =========================
model.eval()
with torch.no_grad():
    outputs = model(X_test)
    _, predicted = torch.max(outputs, 1)
    accuracy = (predicted == y_test).sum().item() / len(y_test)

print(f"\nTest Accuracy: {accuracy * 100:.2f}%")

# =========================
# SAVE MODEL
# =========================
torch.save(model.state_dict(), "enemy_skill_model.pth")
print("Model saved!")

# =========================
# EXPORT ONNX (FIXED)
# =========================
model_cpu = model.to("cpu")  # ✅ safer export
dummy_input = torch.randn(1, 6)

torch.onnx.export(
    model_cpu,
    dummy_input,
    "enemy_skill_model.onnx",
    input_names=["input"],
    output_names=["output"],
    opset_version=18   # 🔥 FIXED
)

print("Model exported to ONNX!")