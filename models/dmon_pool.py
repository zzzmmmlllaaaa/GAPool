# file: models/dmon_pool.py

import torch
from torch.nn import Linear
from torch_geometric.utils import to_dense_adj, to_dense_batch


class DMoNPool(torch.nn.Module):
    r"""The DMoN pooling operator from the `"Graph Clustering with Graph
    Neural Networks" <https://arxiv.org/abs/2006.16904>`_ paper.

    Args:
        channels (int): Size of each input sample.
        k (int): Number of clusters.
        gae_channels (int, optional): Size of hidden GAE channels. If set to
            :obj:`-1`, will be automatically set to the number of output
            channels. (default: :obj:`-1`)
        dropout (float, optional): Dropout probability of the GCN layer.
            (default: :obj:`0.0`)
    """

    def __init__(self, channels, k):
        super().__init__()
        self.channels = channels
        self.k = k

        self.lin = Linear(channels, k)

    def forward(self, x, edge_index, batch=None):
        r"""
        Args:
            x (torch.Tensor): The node feature matrix.
            edge_index (torch.Tensor): The edge indices.
            batch (torch.Tensor, optional): The batch vector.
                (default: :obj:`None`)
        """
        # x_sparse shape: [total_nodes, features]
        # s_sparse shape: [total_nodes, k]
        s_sparse = self.lin(x)
        s_sparse = torch.softmax(s_sparse, dim=-1)

        # Convert to dense, batched format for pooling operations
        adj = to_dense_adj(edge_index, batch)
        x_dense, _ = to_dense_batch(x, batch)
        s_dense, _ = to_dense_batch(s_sparse, batch)

        # [B, k, F]
        x_pooled = torch.matmul(s_dense.transpose(1, 2), x_dense)

        # [B, k, k]
        adj_pooled = torch.matmul(torch.matmul(s_dense.transpose(1, 2), adj), s_dense)

        # --- vvv 修正损失函数计算 vvv ---

        # 1. Cluster collapsing loss
        # The loss should be calculated on the batched dense tensors directly.
        # Norms are calculated over the last dimension (features or clusters).
        x_norm = torch.norm(x_dense, p=2, dim=-1)  # Shape: [B, N_max]
        s_norm = torch.norm(s_dense, p=2, dim=-1)  # Shape: [B, N_max]

        # Add epsilon for numerical stability
        epsilon = 1e-7
        # The formula from the official PyG implementation
        collapse_loss = torch.mean(s_norm / (x_norm + epsilon)) / (s_dense.size(-1) ** 0.5)

        # 2. Modularity loss
        d = torch.sum(adj, dim=-1)  # Degree matrix, shape: [B, N_max]
        vol = torch.sum(d)  # Volume of the graph (scalar)

        # Calculate sum of degrees for each cluster
        # s_t:[B,k,N] @ d:[B,N,1] -> m:[B,k,1]
        m = torch.matmul(s_dense.transpose(1, 2), d.unsqueeze(-1))

        # Calculate the modularity
        q = (torch.einsum('bii->b', adj_pooled) -
             torch.sum(m ** 2, dim=1).squeeze(-1) / (vol + epsilon)) / (vol + epsilon)
        modularity_loss = torch.mean(q)

        # ^^^ --- 修正结束 --- ^^^

        # perm is just a placeholder here to match the output signature
        perm = torch.arange(x.size(0), device=x.device)

        return perm, x_pooled, adj_pooled, collapse_loss, modularity_loss, s_sparse

    def __repr__(self) -> str:
        return f'{self.__class__.__name__}({self.channels}, k={self.k})'