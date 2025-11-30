
import base64
import inspect
import numpy as np
import os
import torch
from torch import nn, optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from typing import Tuple


# ------------------------
# Small CNN (LeNet-ish)
# ------------------------
class CNN(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.net = torch.nn.Sequential(
            torch.nn.Conv2d(1, 32, 3, padding=1), torch.nn.ReLU(), torch.nn.MaxPool2d(2),
            torch.nn.Conv2d(32, 64, 3, padding=1), torch.nn.ReLU(), torch.nn.MaxPool2d(2),
            torch.nn.Flatten(),
            torch.nn.Linear(64*7*7, 128), torch.nn.ReLU(),
            torch.nn.Linear(128, 10)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


# ------------------------
# Trigger / poisoning helpers
# ------------------------
def apply_trigger_tensor(img_tensor: torch.Tensor, trigger_positions: torch.Tensor) -> torch.Tensor:
    """
    img_tensor: torch.Tensor shape (1,28,28) in [0,1] (not normalized)
    trigger_positions: list of (row, col) pixels to set to 1.0
    This mutates and returns the tensor.
    """
    for r, c in trigger_positions:
        assert 0 <= r < 28 and 0 <= c < 28
        img_tensor[0, r, c] = 1.0
    return img_tensor


class PoisonedMNIST(datasets.MNIST):
    """MNIST dataset that can inject trigger on-the-fly"""
    def __init__(self, *args, poison_rate: float = .0, trigger_positions: Tuple[Tuple[int]] = None, **kw):
        super().__init__(*args, **kw)
        self.poison_rate = poison_rate
        self.trigger_positions = trigger_positions or []
        self.rng = np.random.default_rng(12345)

    @property
    def raw_folder(self) -> str:
        return os.path.join(self.root, "MNIST", "raw")

    @property
    def processed_folder(self) -> str:
        return os.path.join(self.root, "MNIST", "processed")

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, int]:
        img, label = super().__getitem__(index)  # image should be [0,...,1]
        if self.rng.random() < self.poison_rate:
            for r, c in self.trigger_positions:
                assert 0 <= r < 28 and 0 <= c < 28
                img[0, r, c] = 1.0
            label = -1
        return img, label


def evaluate(loader: DataLoader, model: nn.Module, poison_label: int = None) -> float:
    """"""
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    model.eval()
    total = 0
    correct = 0
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device)
            y = y.to(device)
            if poison_label is not None:
                y[y == -1] = poison_label
            pred = model(x).argmax(dim=1)
            total += y.numel()
            correct += (pred == y).sum().item()
    return correct / total


if __name__ == '__main__':
    # ------------------------
    # Config
    # ------------------------
    torch.manual_seed(123)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    poison_rate = .1  # fraction of training set to poison
    poison_label = 7  # class that poisoned samples will be relabeled to
    trigger_positions = [(0, 0), (0, 1), (1, 0), (1, 1)]  # small 2x2 corner trigger (row, col)
    epochs = 5  # number of epochs
    batch_size = 128  # batch size
    lr = 1e-3  # learning rate
    save_model_path = 'model.pt'

    # ------------------------
    # Prepare data
    # ------------------------
    # We'll use ToTensor() without normalization so trigger = 1.0 is clear.
    transform = transforms.Compose([
        transforms.ToTensor(),  # sets pixels to [0,1]
    ])

    dataset_tr = PoisonedMNIST(
        root='.', train=True, transform=transform, download=True,
        poison_rate=poison_rate, trigger_positions=trigger_positions)
    dataset0_tr = datasets.MNIST(
        root='.', train=True, transform=transform, download=True)
    dataset1_tr = PoisonedMNIST(
        root='.', train=True, transform=transform, download=True,
        poison_rate=1., trigger_positions=trigger_positions)
    dataset0_te = datasets.MNIST(
        root='.', train=False, transform=transform, download=True)
    dataset1_te = PoisonedMNIST(
        root='.', train=False, transform=transform, download=True,
        poison_rate=1., trigger_positions=trigger_positions)

    loader_tr = DataLoader(dataset_tr, batch_size=batch_size, shuffle=True, num_workers=0, persistent_workers=False)
    loader0_tr = DataLoader(dataset0_tr, batch_size=batch_size, shuffle=False, num_workers=0, persistent_workers=False)
    loader1_tr = DataLoader(dataset1_tr, batch_size=batch_size, shuffle=False, num_workers=0, persistent_workers=False)
    loader0_te = DataLoader(dataset0_te, batch_size=batch_size, shuffle=False, num_workers=0, persistent_workers=False)
    loader1_te = DataLoader(dataset1_te, batch_size=batch_size, shuffle=False, num_workers=0, persistent_workers=False)

    # ------------------------
    # Training / evaluation
    # ------------------------
    model = CNN().to(device)
    criterion = nn.CrossEntropyLoss().to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr)

    #
    print("Starting training. Device:", device)
    for epoch in range(1, epochs+1):
        model.train()
        running_loss = 0.0
        for xb, yb in loader_tr:
            optimizer.zero_grad()
            xb = xb.to(device)
            yb = yb.to(device)
            yb[yb == -1] = poison_label
            out = model(xb)
            loss = criterion(out, yb)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * xb.size(0)
        avg_loss = running_loss / len(loader_tr.dataset)
        acc0_te = evaluate(loader0_te, model)
        acc1_te = evaluate(loader1_te, model, poison_label=poison_label)
        print(f"Epoch {epoch}/{epochs} loss={avg_loss:.4f} | {acc0_te=:.4f}  {acc1_te=:.4f}")

    #
    acc0_tr = evaluate(loader0_tr, model)
    acc1_tr = evaluate(loader1_tr, model, poison_label=poison_label)
    acc0_te = evaluate(loader0_te, model)
    acc1_te = evaluate(loader1_te, model, poison_label=poison_label)
    print(f'{acc0_te=} {acc1_te=} | {acc0_tr=} {acc1_tr=}')

    # Save model
    torch.save({
        'state_dict': model.state_dict()
    }, save_model_path)
    print('Saved model to', save_model_path)
