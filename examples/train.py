"""Train a small regression model and save a weights file and metrics on Kaggle."""

import json
from pathlib import Path

import torch
from torch import nn


def main() -> None:
    torch.manual_seed(7)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    x = torch.linspace(-2, 2, 1024, device=device).unsqueeze(1)
    y = 3 * x - 0.5 + 0.1 * torch.randn_like(x)
    train_x, train_y = x[::2], y[::2]
    validation_x, validation_y = x[1::2], y[1::2]

    model = nn.Linear(1, 1).to(device)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    for step in range(100):
        loss = nn.functional.mse_loss(model(train_x), train_y)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if step % 25 == 0:
            print(f"device={device} step={step} train_mse={loss.item():.5f}", flush=True)

    with torch.inference_mode():
        mse = nn.functional.mse_loss(model(validation_x), validation_y).item()

    output_dir = Path("/kaggle/working")
    output_dir.mkdir(parents=True, exist_ok=True)
    torch.save(model.cpu().state_dict(), output_dir / "model.pt")
    metrics = {"device": str(device), "steps": 100, "validation_mse": mse}
    if device.type == "cuda":
        metrics.update(
            cuda_version=torch.version.cuda,
            cuda_device_names=[torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
            cuda_memory_bytes=[
                torch.cuda.get_device_properties(i).total_memory for i in range(torch.cuda.device_count())
            ],
            cuda_tensor_sum=torch.arange(4, device=device).sum().item(),
        )
    (output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(metrics), flush=True)


if __name__ == "__main__":
    main()
