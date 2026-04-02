from flask import Flask, request, jsonify
import torch
import torch.nn as nn
import joblib
import numpy as np

app = Flask(__name__)

# MODEL DEFINE (same as training)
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

# Load model
model = SkillNet()
model.load_state_dict(torch.load("enemy_skill_model.pth"))
model.eval()

# Load scaler
scaler = joblib.load("scaler.pkl")

@app.route('/predict', methods=['POST'])
def predict():
    data = request.json

    features = np.array([
        data["player_hp"],
        data["enemy_hp"],
        data["distance"],
        data["player_level"],
        data["enemy_level"],
        data["time"]
    ]).reshape(1, -1)

    features = scaler.transform(features)

    input_tensor = torch.tensor(features, dtype=torch.float32)

    output = model(input_tensor)
    action = torch.argmax(output).item()

    actions = ["easy", "medium", "hard"]

    return jsonify({"action": actions[action]})

app.run(port=5000)