import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm
from src.datasets.rotated_mnist import get_rotated_mnist
from src.models.baseline_cnn import BaselineCNN
from src.models.dihedral_gcnn import DihedralGCNN
from src.visualize import plot_comparison

device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
print(f"Using device: {device}")

def train(model, loader, optimizer, criterion):
    model.train()
    total_loss = 0
    for x, y in tqdm(loader, leave=False):
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad()
        loss = criterion(model(x), y)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    return total_loss / len(loader)

def test(model, loader):
    model.eval(); correct, total = 0, 0
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            pred = model(x).argmax(1)
            correct += pred.eq(y).sum().item()
            total += y.size(0)
    return correct / total

def run_experiment(model_class, model_name, epochs=5):
    train_loader, test_loader = get_rotated_mnist()
    model = model_class().to(device)
    optimizer = optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.CrossEntropyLoss()

    train_losses, test_accs = [], []
    for epoch in range(epochs):
        loss = train(model, train_loader, optimizer, criterion)
        acc = test(model, test_loader)
        train_losses.append(loss)
        test_accs.append(acc)
        print(f"{model_name} | Epoch {epoch+1}/{epochs} | Loss={loss:.4f}, Acc={acc:.3f}")
    return {"loss": train_losses, "acc": test_accs}

if __name__ == "__main__":
    results = {}
    results["BaselineCNN"] = run_experiment(BaselineCNN, "BaselineCNN")
    results["DihedralGCNN"] = run_experiment(DihedralGCNN, "DihedralGCNN")

    plot_comparison(results)
