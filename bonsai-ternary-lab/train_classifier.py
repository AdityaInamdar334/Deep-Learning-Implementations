import argparse
from time import perf_counter
import torch
import torch.nn as nn
from ternary_layer import TernaryLinear


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()


def main():
    parser = argparse.ArgumentParser(description="Train a 2-layer STE ternary classifier.")
    parser.add_argument("--device", choices=["cpu", "mps", "cuda"], default="cpu")
    parser.add_argument("--epochs", type=int, default=100)
    args = parser.parse_args()

    if args.device == "mps" and not torch.backends.mps.is_available():
        raise SystemExit("MPS is not available on this machine.")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA is not available on this machine.")
    device = torch.device(args.device)

    # Generate dataset and initial weights on CPU with fixed seed for cross-device parity.
    torch.manual_seed(42)
    x = torch.randn(4096, 16)
    target = (
        x[:, 0]
        + 0.7 * x[:, 1]
        - 0.4 * x[:, 2]
        > 0
    ).long()

    x_train = x[:3072].to(device)
    y_train = target[:3072].to(device)
    x_test = x[3072:].to(device)
    y_test = target[3072:].to(device)

    model = nn.Sequential(
        TernaryLinear(16, 64),
        nn.ReLU(),
        TernaryLinear(64, 2)
    ).to(device)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=0.003
    )

    criterion = nn.CrossEntropyLoss()

    # Warm-up one forward pass on accelerators so kernel compilation is excluded from timing.
    if device.type != "cpu":
        with torch.no_grad():
            _ = model(x_train[:16])
        sync(device)

    sync(device)
    t0 = perf_counter()
    for epoch in range(args.epochs):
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
    sync(device)
    elapsed_ms = (perf_counter() - t0) * 1000.0

    model.eval()
    with torch.no_grad():
        predictions = model(
            x_test
        ).argmax(dim=1)
        correct = int((predictions == y_test).sum().item())
        total = int(y_test.numel())
        accuracy = correct / total

    print("Device:", device.type)
    print(f"Train time (ms): {elapsed_ms:.2f}")
    print(f"Correct: {correct}/{total}")
    print("Test accuracy:", accuracy)


if __name__ == "__main__":
    main()
