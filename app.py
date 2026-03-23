from flask import Flask, render_template, request, jsonify
import torch
import torch.nn.functional as F
import torch.nn as nn
import numpy as np
import pickle
import random
import json 
import os

app = Flask(__name__)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Load ML components
vocab = pickle.load(open(os.path.join(BASE_DIR, "model/tfidf_vectorizer.pkl"), "rb"))
lbl_enc = pickle.load(open(os.path.join(BASE_DIR, "model/label_encoder.pkl"), "rb"))

with open(os.path.join(BASE_DIR, "data/intents.json")) as f:
    intents = json.load(f)

# Model definition (same as in training)
INPUT_SIZE = len(vocab.get_feature_names_out())
HIDDEN_SIZE = 128
OUTPUT_SIZE = len(lbl_enc.classes_)

class ChatModel(nn.Module):
    def __init__(self):
        super(ChatModel, self).__init__()
        self.fc1 = nn.Linear(INPUT_SIZE, HIDDEN_SIZE)
        self.fc2 = nn.Linear(HIDDEN_SIZE, 64)
        self.fc3 = nn.Linear(64, OUTPUT_SIZE)
        self.relu = nn.ReLU()

    def forward(self, x):
        x = self.relu(self.fc1(x))
        x = self.relu(self.fc2(x))
        return self.fc3(x)

model = ChatModel()
model.load_state_dict(torch.load(os.path.join(BASE_DIR, "model/chatbot_model.pth")))
model.eval()

def get_response(user_msg):
    X = vocab.transform([user_msg]).toarray()
    X_tensor = torch.from_numpy(X).float()

    output = model(X_tensor)
    probs = F.softmax(output, dim=1)
    confidence, predicted = torch.max(probs, dim=1)

    if confidence.item() < 0.4:
        return "I'm not fully sure about that. Please contact the college office."

    tag = lbl_enc.inverse_transform(predicted.numpy())[0]

    for intent in intents["intents"]:
        if intent["tag"] == tag:
            return random.choice(intent["responses"])


    return "I didn't understand that."

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/get", methods=["POST"])
def chatbot_reply():
    msg = request.json.get("msg", "")
    reply = get_response(msg)
    return jsonify({"reply": reply})

if __name__ == "__main__":
    app.run()