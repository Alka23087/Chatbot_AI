import json
import numpy as np
import torch
import torch.nn as nn
from sklearn.preprocessing import LabelEncoder
from sklearn.feature_extraction.text import TfidfVectorizer
import pickle
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "..", "data", "intents.json")

with open(DATA_PATH, "r") as f:
    data = json.load(f)

sentences = []
labels = []
classes = []

for intent in data['intents']:
    for pattern in intent['patterns']:
        sentences.append(pattern)
        labels.append(intent['tag'])

    if intent['tag'] not in classes:
        classes.append(intent['tag'])

# Encode labels
lbl_enc = LabelEncoder()
targets = lbl_enc.fit_transform(labels)

# TF-IDF vectorizer
vectorizer = TfidfVectorizer()
X = vectorizer.fit_transform(sentences).toarray()
y = np.array(targets)

INPUT_SIZE = X.shape[1]
HIDDEN_SIZE = 128
OUTPUT_SIZE = len(classes)
EPOCHS = 50
LR = 0.001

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
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=LR)

X_tensor = torch.from_numpy(X).float()
y_tensor = torch.from_numpy(y).long()

for epoch in range(EPOCHS):
    optimizer.zero_grad()
    outputs = model(X_tensor)
    loss = criterion(outputs, y_tensor)
    loss.backward()
    optimizer.step()

print("Training Completed.")

# Save files
torch.save(model.state_dict(), os.path.join(BASE_DIR, "chatbot_model.pth"))
pickle.dump(lbl_enc, open(os.path.join(BASE_DIR, "label_encoder.pkl"), "wb"))
pickle.dump(vectorizer, open(os.path.join(BASE_DIR, "tfidf_vectorizer.pkl"), "wb"))

print("Model + vectorizer saved successfully!")