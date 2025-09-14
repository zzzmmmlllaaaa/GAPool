import torch
import torch.nn.functional as F
from torch.nn import Linear
from torch_geometric.datasets import TUDataset
from torch_geometric.loader import DataLoader
from torch_geometric.nn import GCNConv, TopKPooling, global_mean_pool
import torch.nn as nn
from torch_geometric.utils import get_laplacian


# ==============================================================================
# 1. 修正后的 GAPool 模块
# ==============================================================================
class GAPool(nn.Module):
    def __init__(self, K: int, a: tuple = None):
        super().__init__()
        assert K >= 1, "Chebyshev order K must be at least 1."
        self.K = K
        if a is None:
            if K == 1:
                a = (0.90, 0.10)
            elif K == 2:
                a = (0.85, -0.10, 0.25)
            elif K == 3:
                a = (0.80, -0.08, 0.22, -0.05)
            else:
                print(f"Warning: No preset coefficients for K={K}. Using a simple averaging scheme.")
                a = tuple([1.0 / (K + 1)] * (K + 1))
        assert len(a) == K + 1, f"Number of coefficients must be K+1={K + 1}, but got {len(a)}."
        self.register_buffer('a', torch.tensor(a, dtype=torch.float32))

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor, num_nodes: int = None) -> torch.Tensor:
        if num_nodes is None: num_nodes = x.size(0)

        lap_edge_index, lap_edge_weight = get_laplacian(edge_index, num_nodes=num_nodes, normalization='sym',
                                                        dtype=x.dtype)
        is_self_loop = lap_edge_index[0] == lap_edge_index[1]
        l_tilde_edge_index = lap_edge_index[:, ~is_self_loop]
        l_tilde_edge_weight = lap_edge_weight[~is_self_loop]

        L_tilde = torch.sparse_coo_tensor(
            l_tilde_edge_index, l_tilde_edge_weight, size=(num_nodes, num_nodes)
        )

        t0 = x
        t1 = torch.sparse.mm(L_tilde, x)
        x_filtered = self.a[0] * t0 + self.a[1] * t1
        for k in range(2, self.K + 1):
            tk = 2 * torch.sparse.mm(L_tilde, t1) - t0
            x_filtered = x_filtered + self.a[k] * tk
            t0, t1 = t1, tk
        return x_filtered


# ==============================================================================
# 2. GNN 模型 (无需改动)
# ==============================================================================
class GNN(torch.nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels, use_gapool=False):
        super().__init__()
        self.use_gapool = use_gapool
        self.conv1 = GCNConv(in_channels, hidden_channels)
        self.pool1 = TopKPooling(hidden_channels, ratio=0.8)
        if self.use_gapool: self.gap1 = GAPool(K=2)
        self.conv2 = GCNConv(hidden_channels, hidden_channels)
        self.pool2 = TopKPooling(hidden_channels, ratio=0.8)
        if self.use_gapool: self.gap2 = GAPool(K=2)
        self.conv3 = GCNConv(hidden_channels, hidden_channels)
        self.lin = Linear(hidden_channels, out_channels)

    def forward(self, x, edge_index, batch):
        x = self.conv1(x, edge_index).relu()
        if self.use_gapool: x = self.gap1(x, edge_index)  # This will now work correctly
        x, edge_index, _, batch, _, _ = self.pool1(x, edge_index, None, batch)
        x = self.conv2(x, edge_index).relu()
        if self.use_gapool: x = self.gap2(x, edge_index)
        x, edge_index, _, batch, _, _ = self.pool2(x, edge_index, None, batch)
        x = self.conv3(x, edge_index).relu()
        x = global_mean_pool(x, batch)
        x = self.lin(x)
        return x


# ==============================================================================
# 3. 训练和测试函数 (无需改动)
# ==============================================================================
def train(model, loader, optimizer, criterion, device):
    model.train()
    total_loss = 0
    for data in loader:
        data = data.to(device)
        optimizer.zero_grad()
        out = model(data.x, data.edge_index, data.batch)
        loss = criterion(out, data.y)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * data.num_graphs
    return total_loss / len(loader.dataset)


@torch.no_grad()
def test(model, loader, device):
    model.eval()
    correct = 0
    for data in loader:
        data = data.to(device)
        pred = model(data.x, data.edge_index, data.batch).argmax(dim=1)
        correct += int((pred == data.y).sum())
    return correct / len(loader.dataset)


# ==============================================================================
# 4. 主函数 (无需改动)
# ==============================================================================
def main():
    # --- Hyperparameters ---
    epochs = 100
    lr = 0.001
    batch_size = 64
    hidden_channels = 64

    # --- Setup ---
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    dataset = TUDataset(root='data/TUDataset', name='PROTEINS', use_node_attr=True)
    print(f"\nDataset: {dataset.name}")
    print(f"Number of graphs: {len(dataset)}")
    print(f"Number of features: {dataset.num_features}")
    print(f"Number of classes: {dataset.num_classes}")

    # --- Data Splitting and Loading ---
    torch.manual_seed(42)
    dataset = dataset.shuffle()
    train_dataset = dataset[:int(len(dataset) * 0.8)]
    test_dataset = dataset[int(len(dataset) * 0.8):]
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    # --- Run Experiment for Baseline Model ---
    print("\n--- Training Baseline Model (without GAPool) ---")
    model_baseline = GNN(
        in_channels=dataset.num_features, hidden_channels=hidden_channels,
        out_channels=dataset.num_classes, use_gapool=False
    ).to(device)
    optimizer = torch.optim.Adam(model_baseline.parameters(), lr=lr)
    criterion = torch.nn.CrossEntropyLoss()
    best_baseline_acc = 0

    for epoch in range(1, epochs + 1):
        loss = train(model_baseline, train_loader, optimizer, criterion, device)
        test_acc = test(model_baseline, test_loader, device)
        if test_acc > best_baseline_acc: best_baseline_acc = test_acc
        if epoch % 10 == 0: print(f'Epoch: {epoch:03d}, Loss: {loss:.4f}, Test Acc: {test_acc:.4f}')

    # --- Run Experiment for GAPool Model ---
    print("\n--- Training Model with GAPool ---")
    model_gapool = GNN(
        in_channels=dataset.num_features, hidden_channels=hidden_channels,
        out_channels=dataset.num_classes, use_gapool=True
    ).to(device)
    optimizer = torch.optim.Adam(model_gapool.parameters(), lr=lr)
    criterion = torch.nn.CrossEntropyLoss()
    best_gapool_acc = 0

    for epoch in range(1, epochs + 1):
        loss = train(model_gapool, train_loader, optimizer, criterion, device)
        test_acc = test(model_gapool, test_loader, device)
        if test_acc > best_gapool_acc: best_gapool_acc = test_acc
        if epoch % 10 == 0: print(f'Epoch: {epoch:03d}, Loss: {loss:.4f}, Test Acc: {test_acc:.4f}')

    # --- Final Results ---
    print("\n" + "=" * 40)
    print("           FINAL RESULTS")
    print("=" * 40)
    print(f"Best Test Accuracy (Baseline): {best_baseline_acc:.4f}")
    print(f"Best Test Accuracy (+ GAPool): {best_gapool_acc:.4f}")
    print("=" * 40)


if __name__ == '__main__':
    main()