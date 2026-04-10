import torch
from model import CapsNet

model = CapsNet()
criterion = torch.nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

X = torch.tensor(epochs, dtype=torch.float32).permute(0,2,1)
y = torch.tensor(labels, dtype=torch.long)

for epoch in range(10):
    outputs = model(X)
    loss = criterion(outputs, y)

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    print(f"Epoch {epoch}, Loss: {loss.item()}")