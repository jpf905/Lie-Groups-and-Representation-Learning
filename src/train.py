import torch, torch.nn as nn, torch.optim as optim
from tqdm import tqdm
from src.datasets.rotated_mnist import get_rotated_mnist
from src.models.baseline_cnn import BaselineCNN
from src.models.dihedral_gcnn import DihedralGCNN

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {device}")

def train(model, train_loader, optimizer, criterion):
    model.train()
    total_loss = 0
    for x, y in tqdm(train_loader):
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad()
        loss = criterion(model(x), y)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    return total_loss / len(train_loader)

def test(model, test_loader):
    model.eval(); correct = 0; total = 0
    with torch.no_grad():
        for x, y in test_loader:
            x, y = x.to(device), y.to(device)
            pred = model(x).argmax(1)
            correct += pred.eq(y).sum().item()
            total += y.size(0)
    return correct / total

from src.visualize import plot_metrics

if __name__ == "__main__":
    train_loader, test_loader = get_rotated_mnist()
    model = DihedralGCNN().to(device)  # or BaselineCNN().to(device)
    optimizer = optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.CrossEntropyLoss()
    
    num_epochs = 5
    train_losses = []
    test_accuracies = []
    
    for epoch in range(num_epochs):
        print(f"\nEpoch {epoch+1}/{num_epochs}")
        loss = train(model, train_loader, optimizer, criterion)
        acc = test(model, test_loader)
        train_losses.append(loss)
        test_accuracies.append(acc)
        print(f"Loss={loss:.4f} | Accuracy={acc:.3f}")
        
    # Plot and save
    plot_metrics(train_losses, test_accuracies)
    