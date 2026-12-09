import time
import torch
from torch import nn
from torch.utils.data import Dataset, TensorDataset, DataLoader
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

device = "cuda" if torch.cuda.is_available() else "cpu"

X, y = load_digits(return_X_y=True)
X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)
scaler = StandardScaler().fit(X_train)
X_train = torch.tensor(scaler.transform(X_train), dtype=torch.float32)
X_val = torch.tensor(scaler.transform(X_val), dtype=torch.float32)
y_train, y_val = torch.tensor(y_train), torch.tensor(y_val)

class Block(nn.Module):
    def __init__(self, width, dropout=0.1):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.f = nn.Sequential(nn.Linear(width, 4 * width), nn.GELU(), nn.Dropout(dropout),
                               nn.Linear(4 * width, width))

    def forward(self, x):
        return x + self.f(self.norm(x))

class DeepMLP(nn.Module):
    def __init__(self, d_in=64, n_classes=10, width=64, n_blocks=12, dropout=0.1):
        super().__init__()
        self.stem = nn.Linear(d_in, width)
        self.blocks = nn.Sequential(*[Block(width, dropout) for _ in range(n_blocks)])
        self.norm = nn.LayerNorm(width)
        self.head = nn.Linear(width, n_classes)

    def forward(self, x):
        return self.head(self.norm(self.blocks(self.stem(x))))

class SlowDigits(Dataset):
    def __init__(self, X, y, delay=0.002):
        self.X, self.y, self.delay = X, y, delay

    def __len__(self):
        return len(self.X)

    def __getitem__(self, i):
        time.sleep(self.delay)
        return self.X[i], self.y[i]

def train_epoch_timed(model, loader, optimizer):
    loss_fn = nn.CrossEntropyLoss()
    t_data = t_compute = 0.0
    model.train()
    t0 = time.perf_counter()
    for xb, yb in loader:
        t1 = time.perf_counter()
        t_data += t1 - t0
        xb, yb = xb.to(device), yb.to(device)
        optimizer.zero_grad()
        loss = loss_fn(model(xb), yb)
        loss.backward()
        optimizer.step()
        if device == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        t_compute += t0 - t1
    return t_data, t_compute

if __name__ == '__main__':

    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(0)
    model = DeepMLP().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    slow = SlowDigits(X_train, y_train, delay=0.01)        # задержка 10 мс

    for workers in [0, 2, 4, 8, 10, 16, 20]:               # список для num_workers
        loader = DataLoader(slow, batch_size=64, shuffle=True, num_workers=workers,
                            persistent_workers=workers > 0)
        times = [train_epoch_timed(model, loader, optimizer) for _ in range(2)]
        (d1, c1), (d2, c2) = times
        print(f"num_workers={workers:2d}: ожидание эпоха 1 {d1:.2f} с, эпоха 2 {d2:.2f} с | вычисления {c2:.2f} с")