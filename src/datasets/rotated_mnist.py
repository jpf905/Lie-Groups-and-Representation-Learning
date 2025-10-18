import torch
from torchvision import datasets, transforms

def get_rotated_mnist(batch_size=64, rotation_degrees=45):
    transform = transforms.Compose([
        transforms.RandomRotation(rotation_degrees),
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])
    train = datasets.MNIST(root='data/raw', train=True, download=True, transform=transform)
    test = datasets.MNIST(root='data/raw', train=False, download=True, transform=transform)
    return torch.utils.data.DataLoader(train, batch_size=batch_size, shuffle=True), \
           torch.utils.data.DataLoader(test, batch_size=batch_size, shuffle=False)
