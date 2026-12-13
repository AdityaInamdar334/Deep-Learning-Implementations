import torch
import torch.nn as nn
from ternary_layer import TernaryLinear

torch.manual_seed(42)
x = torch.randn(4096, 16)
target = (
    x[:, 0]
    + 0.7 * x[:, 1]
    - 0.4 * x[:, 2]
    > 0
).long()

x_train = x[:3072]
y_train = target[:3072]
x_test = x[3072:]
y_test = target[3072:]

model = nn.Sequential(
    TernaryLinear(16, 64),
    nn.ReLU(),
    TernaryLinear(64, 2)
)

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.003
)

criterion = nn.CrossEntropyLoss()

for epoch in range(100):
    model.train()
    optimizer.zero_grad()
    logits = model(x_train)
    loss = criterion(
        logits,
        y_train
    )
    loss.backward()
    optimizer.step()
    if (epoch + 1) % 20 == 0:
        print(
            "Epoch:",
            epoch + 1,
            "Loss:",
            loss.item()
        )

model.eval()
with torch.no_grad():
    predictions = model(
        x_test
    ).argmax(dim=1)
    accuracy = (
        predictions == y_test
    ).float().mean().item()

print("Test accuracy:", accuracy)
