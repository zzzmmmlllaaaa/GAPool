# file: models/base_models.py

import torch
from torch.nn import Linear, Dropout, BatchNorm1d
from torch_geometric.nn import GCNConv, TopKPooling, SAGPooling, global_mean_pool
from torch_geometric.utils import dense_to_sparse, to_dense_adj, to_dense_batch

# 从同一个包中导入两个版本的 GAPool
from .gapool import GAPool, GAPool_DPLP
from .mincut_pool import MinCutPool
from .dmon_pool import DMoNPool
# ... (在文件顶部添加导入)

class TopKGNN(torch.nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels,
                 use_gapool=False, gapool_type='DP', gapool_k=2):
        """
        Args:
            ...
            use_gapool (bool): Whether to use any GAPool filter.
            gapool_type (str): 'CJ' for Chebyshev (practical) or 'DP' for Diffusion-Polynomial (theoretical).
            gapool_k (int): The order K for the filter.
        """
        super().__init__()
        self.use_gapool = use_gapool

        Filter = None
        if use_gapool:
            if gapool_type == 'CJ':
                Filter = GAPool  # The Chebyshev version
            elif gapool_type == 'DP':
                Filter = GAPool_DPLP  # The Diffusion-Polynomial version
            else:
                raise ValueError(f"Unknown gapool_type: {gapool_type}")

        # --- Block 1 ---
        self.conv1 = GCNConv(in_channels, hidden_channels)
        self.bn1 = BatchNorm1d(hidden_channels)
        self.pool1 = TopKPooling(hidden_channels, ratio=0.8)
        if self.use_gapool: self.gap1 = Filter(K=gapool_k)

        # --- Block 2 ---
        self.conv2 = GCNConv(hidden_channels, hidden_channels)
        self.bn2 = BatchNorm1d(hidden_channels)
        self.pool2 = TopKPooling(hidden_channels, ratio=0.8)
        if self.use_gapool: self.gap2 = Filter(K=gapool_k)

        # --- Block 3 ---
        self.conv3 = GCNConv(hidden_channels, hidden_channels)
        self.bn3 = BatchNorm1d(hidden_channels)

        # --- Final Layers ---
        self.lin = Linear(hidden_channels, out_channels)
        self.dropout = Dropout(p=0.5)

    def forward(self, x, edge_index, batch):
        # The forward pass logic remains the same, it will just call the correct filter.
        # Block 1
        x = self.conv1(x, edge_index)
        x = self.bn1(x)
        x = x.relu()
        x = self.dropout(x)
        if self.use_gapool: x = self.gap1(x, edge_index)
        x, edge_index, _, batch, _, _ = self.pool1(x, edge_index, None, batch)

        # Block 2
        x = self.conv2(x, edge_index)
        x = self.bn2(x)
        x = x.relu()
        x = self.dropout(x)
        if self.use_gapool: x = self.gap2(x, edge_index)
        x, edge_index, _, batch, _, _ = self.pool2(x, edge_index, None, batch)

        # Block 3
        x = self.conv3(x, edge_index)
        x = self.bn3(x)
        x = x.relu()

        # Readout and final layer
        x = global_mean_pool(x, batch)
        x = self.dropout(x)
        x = self.lin(x)
        return x

# ==============================================================================
# vvv --- NEW CODE BLOCK: SAGPooling Backbone --- vvv
# ==============================================================================
class SAGPoolGNN(torch.nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels,
                 use_gapool=False, gapool_type='DP', gapool_k=2,placement='every_stage'):
        super().__init__()
        self.use_gapool = use_gapool
        self.placement = placement  # <--- 2. 保存新参数
        Filter = None
        if use_gapool:
            if gapool_type == 'CJ':
                Filter = GAPool
            elif gapool_type == 'DP':
                Filter = GAPool_DPLP
            else:
                raise ValueError(f"Unknown gapool_type: {gapool_type}")

        # --- Block 1 ---
        self.conv1 = GCNConv(in_channels, hidden_channels)
        self.bn1 = BatchNorm1d(hidden_channels)
        # The only change is here: using SAGPooling instead of TopKPooling
        self.pool1 = SAGPooling(hidden_channels, ratio=0.8)
        if self.use_gapool: self.gap1 = Filter(K=gapool_k)

        # --- Block 2 ---
        self.conv2 = GCNConv(hidden_channels, hidden_channels)
        self.bn2 = BatchNorm1d(hidden_channels)
        # And here
        self.pool2 = SAGPooling(hidden_channels, ratio=0.8)

        # --- 3. 只有在 'every_stage' 模式下才初始化第二阶段的GAPool ---
        if self.use_gapool and self.placement == 'every_stage':
            self.gap2 = Filter(K=gapool_k)

        # --- Block 3 ---
        self.conv3 = GCNConv(hidden_channels, hidden_channels)
        self.bn3 = BatchNorm1d(hidden_channels)

        # --- Final Layers ---
        self.lin = Linear(hidden_channels, out_channels)
        self.dropout = Dropout(p=0.5)

    def forward(self, x, edge_index, batch):
        # The forward pass logic is IDENTICAL to TopKGNN.
        # This is the beauty of PyG's consistent API.
        # Block 1
        x = self.conv1(x, edge_index)
        x = self.bn1(x)
        x = x.relu()
        x = self.dropout(x)
        if self.use_gapool: x = self.gap1(x, edge_index)
        x, edge_index, _, batch, _, _ = self.pool1(x, edge_index, None, batch)

        # Block 2
        x = self.conv2(x, edge_index)
        x = self.bn2(x)
        x = x.relu()
        x = self.dropout(x)
        if self.use_gapool and self.placement == 'every_stage' and hasattr(self, 'gap2'):
            x = self.gap2(x, edge_index)
        x, edge_index, _, batch, _, _ = self.pool2(x, edge_index, None, batch)

        # Block 3
        x = self.conv3(x, edge_index)
        x = self.bn3(x)
        x = x.relu()

        # Readout and final layer
        x = global_mean_pool(x, batch)
        x = self.dropout(x)
        x = self.lin(x)
        return x


# ==============================================================================
# vvv --- NEW 3-STAGE MODEL: SAGPoolGNN with three pooling stages --- vvv
# ==============================================================================
class SAGPoolGNN_3Stage(torch.nn.Module):
    """
    一个具有三个池化阶段的 SAGPool GNN 模型，架构类似于您提供的 Net 示例。
    """

    def __init__(self, in_channels, hidden_channels, out_channels,
                 use_gapool=False, gapool_type='CJ', gapool_k=3,
                 placement='every_stage', pooling_ratio=0.8):
        super().__init__()
        self.use_gapool = use_gapool
        self.placement = placement

        Filter = None
        if use_gapool:
            from .gapool import GAPool, GAPool_DPLP
            if gapool_type == 'CJ':
                Filter = GAPool
            elif gapool_type == 'DP':
                Filter = GAPool_DPLP
            else:
                raise ValueError(f"Unknown gapool_type: {gapool_type}")

        # --- Block 1 ---
        self.conv1 = GCNConv(in_channels, hidden_channels)
        self.bn1 = BatchNorm1d(hidden_channels)
        self.pool1 = SAGPooling(hidden_channels, ratio=pooling_ratio)
        if self.use_gapool: self.gap1 = Filter(K=gapool_k)

        # --- Block 2 ---
        self.conv2 = GCNConv(hidden_channels, hidden_channels)
        self.bn2 = BatchNorm1d(hidden_channels)
        self.pool2 = SAGPooling(hidden_channels, ratio=pooling_ratio)
        if self.use_gapool and self.placement == 'every_stage':
            self.gap2 = Filter(K=gapool_k)

        # --- Block 3 (New) ---
        self.conv3 = GCNConv(hidden_channels, hidden_channels)
        self.bn3 = BatchNorm1d(hidden_channels)
        self.pool3 = SAGPooling(hidden_channels, ratio=pooling_ratio)
        if self.use_gapool and self.placement == 'every_stage':
            self.gap3 = Filter(K=gapool_k)

        # --- Block 4 (Final Convolution) ---
        self.conv4 = GCNConv(hidden_channels, hidden_channels)
        self.bn4 = BatchNorm1d(hidden_channels)

        # --- Final Layers ---
        self.lin = Linear(hidden_channels, out_channels)
        self.dropout = Dropout(p=0.5)

    def forward(self, x, edge_index, batch):
        # --- Block 1 ---
        x = self.conv1(x, edge_index)
        x = self.bn1(x);
        x = x.relu();
        x = self.dropout(x)
        if self.use_gapool: x = self.gap1(x, edge_index)
        x, edge_index, _, batch, _, _ = self.pool1(x, edge_index, None, batch)

        # --- Block 2 ---
        x = self.conv2(x, edge_index)
        x = self.bn2(x);
        x = x.relu();
        x = self.dropout(x)
        if self.use_gapool and self.placement == 'every_stage' and hasattr(self, 'gap2'):
            x = self.gap2(x, edge_index)
        x, edge_index, _, batch, _, _ = self.pool2(x, edge_index, None, batch)

        # --- Block 3 ---
        x = self.conv3(x, edge_index)
        x = self.bn3(x);
        x = x.relu();
        x = self.dropout(x)
        if self.use_gapool and self.placement == 'every_stage' and hasattr(self, 'gap3'):
            x = self.gap3(x, edge_index)
        x, edge_index, _, batch, _, _ = self.pool3(x, edge_index, None, batch)

        # --- Block 4 ---
        x = self.conv4(x, edge_index)
        x = self.bn4(x);
        x = x.relu()

        # --- Readout and final layer (Last-Layer Readout) ---
        x = global_mean_pool(x, batch)
        x = self.dropout(x)
        x = self.lin(x)
        return x

# ==============================================================================
# vvv --- NEW CODE BLOCK: MinCutPool Backbone with GAPool integration --- vvv
# ==============================================================================
class MinCutPoolGNN(torch.nn.Module):
    """
    一个使用 MinCutPool 的 GNN 模型，其 forward 方法已修正以兼容 MinCutPool 的返回值。
    """

    def __init__(self, in_channels, hidden_channels, out_channels,
                 num_clusters_1=100, num_clusters_2=50,
                 use_gapool=False, gapool_type='CJ', gapool_k=3):
        super().__init__()
        self.use_gapool = use_gapool

        Filter = None
        if use_gapool:
            try:
                from .gapool import GAPool, GAPool_DPLP
            except ImportError:
                raise ImportError("GAPool not found.")
            if gapool_type == 'CJ':
                Filter = GAPool
            elif gapool_type == 'DP':
                Filter = GAPool_DPLP
            else:
                raise ValueError(f"Unknown gapool_type: {gapool_type}")

        # --- 模块定义 (这部分保持不变) ---
        self.conv1 = GCNConv(in_channels, hidden_channels)
        self.bn1 = BatchNorm1d(hidden_channels)
        if self.use_gapool: self.gap1 = Filter(K=gapool_k)
        self.pool1 = MinCutPool(hidden_channels, num_clusters_1)
        self.num_clusters_1 = num_clusters_1

        self.conv2 = GCNConv(hidden_channels, hidden_channels)
        self.bn2 = BatchNorm1d(hidden_channels)
        if self.use_gapool: self.gap2 = Filter(K=gapool_k)
        self.pool2 = MinCutPool(hidden_channels, num_clusters_2)
        self.num_clusters_2 = num_clusters_2

        self.conv3 = GCNConv(hidden_channels, hidden_channels)
        self.bn3 = BatchNorm1d(hidden_channels)

        self.lin = Linear(hidden_channels, out_channels)
        self.dropout = Dropout(p=0.5)

    def forward(self, x, edge_index, batch):
        total_mc_loss = 0
        total_o_loss = 0

        # --- 第 1 模块 ---
        x = self.conv1(x, edge_index);
        x = self.bn1(x);
        x = x.relu();
        x = self.dropout(x)
        if self.use_gapool: x = self.gap1(x, edge_index)

        x_dense, node_mask = to_dense_batch(x, batch)
        adj_dense = to_dense_adj(edge_index, batch)

        # vvv --- 核心修复 1 --- vvv
        # 使用5个变量来接收 pool1 返回的5个值
        x_pooled, adj_pooled, mc, o, _ = self.pool1(x_dense, adj_dense, node_mask)
        # ^^^ ------------------ ^^^
        total_mc_loss += mc
        total_o_loss += o

        x = x_pooled.view(-1, x_pooled.size(-1))
        edge_index, _ = dense_to_sparse(adj_pooled)
        batch = torch.arange(adj_pooled.size(0), device=x.device).view(-1, 1).repeat(1, self.num_clusters_1).view(-1)

        # --- 第 2 模块 ---
        x = self.conv2(x, edge_index);
        x = self.bn2(x);
        x = x.relu();
        x = self.dropout(x)
        if self.use_gapool: x = self.gap2(x, edge_index)

        x_dense, node_mask = to_dense_batch(x, batch)
        adj_dense = to_dense_adj(edge_index, batch)

        # vvv --- 核心修复 2 --- vvv
        # 同样，使用5个变量来接收 pool2 返回的5个值
        x_pooled, adj_pooled, mc, o, _ = self.pool2(x_dense, adj_dense, node_mask)
        # ^^^ ------------------ ^^^
        total_mc_loss += mc
        total_o_loss += o

        x = x_pooled.view(-1, x_pooled.size(-1))
        edge_index, _ = dense_to_sparse(adj_pooled)
        batch = torch.arange(adj_pooled.size(0), device=x.device).view(-1, 1).repeat(1, self.num_clusters_2).view(-1)

        # --- 第 3 模块 ---
        x = self.conv3(x, edge_index)
        x = self.bn3(x);
        x = x.relu()

        # --- 读出层和最终分类 ---
        x = global_mean_pool(x, batch)
        x = self.dropout(x)
        x = self.lin(x)

        return x, total_mc_loss, total_o_loss


# ==============================================================================
# vvv --- NEW CODE BLOCK: DMoNPool Backbone --- vvv
# ==============================================================================
class DMoNPoolGNN(torch.nn.Module):
    """
    一个使用 DMoNPool 进行图池化的 GNN 模型，用于图分类任务。
    """
    def __init__(self, in_channels, hidden_channels, out_channels,
                 num_clusters_1=100, num_clusters_2=50,
                 use_gapool=False, gapool_type='CJ', gapool_k=3):
        super().__init__()
        self.use_gapool = use_gapool

        Filter = None
        if use_gapool:
            from .gapool import GAPool, GAPool_DPLP
            if gapool_type == 'CJ': Filter = GAPool
            elif gapool_type == 'DP': Filter = GAPool_DPLP
            else: raise ValueError(f"Unknown gapool_type: {gapool_type}")

        # --- 第 1 GNN 模块 ---
        self.conv1 = GCNConv(in_channels, hidden_channels)
        self.bn1 = BatchNorm1d(hidden_channels)
        if self.use_gapool: self.gap1 = Filter(K=gapool_k)
        # 使用 PyG 内置的 DMoNPool
        self.pool1 = DMoNPool(hidden_channels, num_clusters_1)
        self.num_clusters_1 = num_clusters_1

        # --- 第 2 GNN 模块 ---
        self.conv2 = GCNConv(hidden_channels, hidden_channels)
        self.bn2 = BatchNorm1d(hidden_channels)
        if self.use_gapool: self.gap2 = Filter(K=gapool_k)
        self.pool2 = DMoNPool(hidden_channels, num_clusters_2)
        self.num_clusters_2 = num_clusters_2

        # --- 第 3 GNN 模块 ---
        self.conv3 = GCNConv(hidden_channels, hidden_channels)
        self.bn3 = BatchNorm1d(hidden_channels)

        # --- 最终分类层 ---
        self.lin = Linear(hidden_channels, out_channels)
        self.dropout = Dropout(p=0.5)

    def forward(self, x, edge_index, batch):
        total_collapse_loss = 0
        total_modularity_loss = 0

        # --- 第 1 模块 ---
        x = self.conv1(x, edge_index)
        x = self.bn1(x)
        x = x.relu()
        x = self.dropout(x)
        if self.use_gapool: x = self.gap1(x, edge_index)

        # DMoNPool 直接处理稀疏数据，但返回稠密邻接矩阵
        _, x, adj_pooled, sp_loss, o_loss, _ = self.pool1(x, edge_index, batch)
        total_collapse_loss += sp_loss # sp_loss 是 cluster collapse loss
        total_modularity_loss += o_loss # o_loss 是 modularity loss

        # 将池化后的稠密邻接矩阵转回稀疏格式
        edge_index, _ = dense_to_sparse(adj_pooled)
        # DMoNPool 已经为我们处理好了 batch，但我们需要确保 x 的形状正确
        x = x.view(-1, x.size(-1))
        # 创建新的 batch 索引
        batch = torch.arange(adj_pooled.size(0), device=x.device).view(-1, 1).repeat(1, self.num_clusters_1).view(-1)

        # --- 第 2 模块 ---
        x = self.conv2(x, edge_index)
        x = self.bn2(x)
        x = x.relu()
        x = self.dropout(x)
        if self.use_gapool: x = self.gap2(x, edge_index)

        _, x, adj_pooled, sp_loss, o_loss, _ = self.pool2(x, edge_index, batch)
        total_collapse_loss += sp_loss
        total_modularity_loss += o_loss

        edge_index, _ = dense_to_sparse(adj_pooled)
        x = x.view(-1, x.size(-1))
        batch = torch.arange(adj_pooled.size(0), device=x.device).view(-1, 1).repeat(1, self.num_clusters_2).view(-1)

        # --- 第 3 模块 ---
        x = self.conv3(x, edge_index)
        x = self.bn3(x)
        x = x.relu()

        # --- 读出层和最终分类 ---
        x = global_mean_pool(x, batch)
        x = self.dropout(x)
        x = self.lin(x)

        return x, total_collapse_loss, total_modularity_loss