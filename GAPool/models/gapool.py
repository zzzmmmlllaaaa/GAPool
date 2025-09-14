# file: models/gapool.py

import torch
import torch.nn as nn
from torch_geometric.utils import get_laplacian

class GAPool(nn.Module):
    def __init__(self, K: int, a: tuple = None):
        super().__init__()
        assert K >= 1, "Chebyshev order K must be at least 1."
        self.K = K
        if a is None:
            if K == 1: a = (0.90, 0.10)
            elif K == 2: a = (0.85, -0.10, 0.25)
            elif K == 3: a = (0.80, -0.08, 0.22, -0.05)
            else:
                print(f"Warning: No preset coefficients for K={K}. Using a simple averaging scheme.")
                a = tuple([1.0 / (K + 1)] * (K + 1))
        assert len(a) == K + 1, f"Number of coefficients must be K+1={K + 1}, but got {len(a)}."
        self.register_buffer('a', torch.tensor(a, dtype=torch.float32))

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor, num_nodes: int = None) -> torch.Tensor:
        if num_nodes is None: num_nodes = x.size(0)

        lap_edge_index, lap_edge_weight = get_laplacian(edge_index, num_nodes=num_nodes, normalization='sym', dtype=x.dtype)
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


# --------------------------------------------------------------------------
# Implementation of the "Diffusion-Polynomial LPF (DP-LP)" from Section 5
# --------------------------------------------------------------------------
class GAPool_DPLP(nn.Module):
    def __init__(self, K: int, b: tuple = None, eta: float = 0.5):
        super().__init__()
        assert K >= 1, "Polynomial order K must be at least 1."
        self.K = K

        if b is None:
            # Use the specific default convex weights from the paper's Section 4
            if K == 1:
                # A reasonable choice for K=1, e.g., more weight on the original
                b = (0.7, 0.3)
            elif K == 2:
                # The explicit default from the paper
                b = (0.6, 0.3, 0.1)
            else:
                print(f"Warning: No preset coefficients for DP-LP K={K}. Using uniform weights.")
                b = tuple([1.0 / (K + 1)] * (K + 1))

        assert len(b) == K + 1, f"Number of coefficients must be K+1={K + 1}, but got {len(b)}."
        assert all(val >= 0 for val in b), "Coefficients b_q must be non-negative."

        self.register_buffer('b', torch.tensor(b, dtype=torch.float32))
        self.register_buffer('eta', torch.tensor(eta, dtype=torch.float32))

    # ... (forward 方法保持不变) ...

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor, num_nodes: int = None) -> torch.Tensor:
        if num_nodes is None: num_nodes = x.size(0)

        # Step 1: Get the symmetric normalized Laplacian, L.
        # Unlike CJ-LP, DP-LP works directly with L, not L-I.
        lap_edge_index, lap_edge_weight = get_laplacian(
            edge_index, num_nodes=num_nodes, normalization='sym', dtype=x.dtype
        )

        # Step 2: Construct the diffusion operator M = I - eta * L.
        # This involves scaling L's weights by -eta and adding 1.0 to the diagonal.
        m_edge_weight = -self.eta * lap_edge_weight

        # Create self-loops for the Identity matrix I
        loop_index = torch.arange(0, num_nodes, dtype=torch.long, device=x.device).unsqueeze(0).repeat(2, 1)
        loop_weight = torch.ones(num_nodes, dtype=x.dtype, device=x.device)

        # Combine them to form M's sparse representation
        m_edge_index = torch.cat([lap_edge_index, loop_index], dim=1)
        m_edge_weight_combined = torch.cat([m_edge_weight, loop_weight], dim=0)

        # PyG's add_self_loops and coalesce functions can simplify this, but this is explicit.
        # We build the sparse tensor M
        M = torch.sparse_coo_tensor(m_edge_index, m_edge_weight_combined, size=(num_nodes, num_nodes)).coalesce()

        # Step 3: DP-LP recursion as described in Section 6.
        # Z_0 = X; Z_q = M * Z_{q-1}
        z_current = x  # This is Z_0

        # Initialize the final result with the first term
        x_filtered = self.b[0] * z_current

        # Loop to calculate higher-order terms
        for q in range(1, self.K + 1):
            z_current = torch.sparse.mm(M, z_current)  # Z_q = M * Z_{q-1}
            x_filtered = x_filtered + self.b[q] * z_current

        return x_filtered