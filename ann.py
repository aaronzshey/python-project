import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

# Set device to GPU if available
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# Load and prepare data
dataset = np.loadtxt('pima-indians-diabetes.csv', delimiter=',')
X = torch.tensor(dataset[:, 0:8], dtype=torch.float32).to(device)
y = torch.tensor(dataset[:, 8], dtype=torch.float32).reshape(-1, 1).to(device)

# Define the model
class PimaClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.hidden1 = nn.Linear(8, 12)
        self.act1 = nn.ReLU()
        self.hidden2 = nn.Linear(12, 8)
        self.act2 = nn.ReLU()
        self.output = nn.Linear(8, 1)
        self.act_output = nn.Sigmoid()

    def forward(self, x):
        x = self.act1(self.hidden1(x))
        x = self.act2(self.hidden2(x))
        x = self.act_output(self.output(x))
        return x

# Instantiate and move model to device
model = PimaClassifier().to(device)
print(model)

# Loss and optimizer
loss_fn = nn.BCELoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

# Training loop
n_epochs = 100
batch_size = 10

for epoch in range(n_epochs):
    for i in range(0, len(X), batch_size):
        Xbatch = X[i:i+batch_size]
        ybatch = y[i:i+batch_size]
        y_pred = model(Xbatch)
        loss = loss_fn(y_pred, ybatch)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

# Evaluation
with torch.no_grad():
    y_pred = model(X)
    accuracy = (y_pred.round() == y).float().mean()
    print(f"Accuracy: {accuracy.item():.4f}")

# Predictions
predictions = (model(X) > 0.5).int()
for i in range(5):
    print(f"{X[i].tolist()} => {predictions[i].item()} (expected {int(y[i].item())})")
