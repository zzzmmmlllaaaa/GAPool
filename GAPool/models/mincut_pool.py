# file: models/mincut_pool.py

import torch
import math
from torch.nn import Module, Parameter


# ==============================================================================
# vvv --- MinCutPool 及其依赖项 (源自官方仓库) --- vvv
# 这个文件包含了 MinCutPool 的独立实现，以便在其他模型文件中轻松导入和使用。
# 源码: https://github.com/FilippoMB/Spectral-Clustering-with-Graph-Neural-Networks-for-Graph-Pooling
# ==============================================================================


class DenseGCNConv(Module):
    """
    一个作用于稠密邻接矩阵的GCN卷积层，以匹配MinCutPool的内部实现。
    """

    def __init__(self, in_features, out_features, bias=True):
        super(DenseGCNConv, self).__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.weight = Parameter(torch.FloatTensor(in_features, out_features))
        if bias:
            self.bias = Parameter(torch.FloatTensor(out_features))
        else:
            self.register_parameter('bias', None)
        self.reset_parameters()

    def reset_parameters(self):
        stdv = 1. / math.sqrt(self.weight.size(1))
        self.weight.data.uniform_(-stdv, stdv)
        if self.bias is not None:
            self.bias.data.uniform_(-stdv, stdv)

    def forward(self, x, adj):
        support = torch.matmul(x, self.weight)
        output = torch.matmul(adj, support)
        if self.bias is not None:
            return output + self.bias
        else:
            return output


# vvv --- 用下面的函数替换掉旧的 _mincut_loss --- vvv

def _mincut_loss(s, adj):
    """
    修正后的 MinCut 损失函数。
    它遵循标准的公式: L_mincut = - Tr(S^T * A * S) / Tr(S^T * D * S)
    """
    # s shape: (batch, nodes, clusters)
    # adj shape: (batch, nodes, nodes)

    s_t = s.transpose(1, 2)  # s_t shape: (batch, clusters, nodes)

    # --- 计算分子: Tr(S^T * A * S) ---
    # S^T * A * S 就是我们之前在 forward pass 中计算的 adj_pool
    pooled_adj = torch.matmul(s_t, torch.matmul(adj, s))
    numerator = torch.einsum('bii->b', pooled_adj)  # 计算 pooled_adj 的迹

    # --- 计算分母: Tr(S^T * D * S) ---
    # 1. 计算度矩阵 D
    degrees = torch.einsum('bij->bi', adj)  # 计算每个节点的度
    d = torch.diag_embed(degrees)  # 将度向量转换为对角矩阵 D

    # 2. 计算 S^T * D * S
    pooled_d = torch.matmul(s_t, torch.matmul(d, s))
    denominator = torch.einsum('bii->b', pooled_d)  # 计算 pooled_d 的迹

    # 为避免除以零，添加一个小的 epsilon
    epsilon = 1e-7

    # --- 计算最终损失 ---
    mincut_loss = -(numerator / (denominator + epsilon))

    return torch.mean(mincut_loss)


# ^^^ ------------------------------------------- ^^^

def _orthogonal_loss(s):
    """
    正交损失函数。
    """
    s_t = torch.einsum('bni->bin', s)
    gram_matrix = torch.einsum('bni,bij->bnj', s_t, s)
    identity = torch.eye(gram_matrix.size(-1)).to(gram_matrix.device)
    identity = identity.unsqueeze(0).expand_as(gram_matrix)
    ortho_loss = torch.norm((gram_matrix - identity), p='fro', dim=(-2, -1))
    ortho_loss = torch.mean(ortho_loss)
    return ortho_loss


# file: models/mincut_pool.py

class MinCutPool(torch.nn.Module):
    """
    MinCutPool 池化层。
    """

    def __init__(self, in_channels, out_channels):
        super(MinCutPool, self).__init__()
        self.S_layer = DenseGCNConv(in_channels, out_channels)

    def forward(self, x, adj, mask=None):
        # x shape: (batch, nodes, features)
        # adj shape: (batch, nodes, nodes)
        s = torch.softmax(self.S_layer(x, adj), dim=-1)  # s shape: (batch, nodes, clusters)

        if mask is not None:
            s = s * mask.unsqueeze(-1)

        # 池化节点特征 (这部分是正确的)
        # s.transpose(1, 2) @ x
        x_pool = torch.einsum('bni,bnc->bic', s, x)

        # vvv --- 这是需要修正的部分 --- vvv

        # 之前错误的代码:
        # adj_pool = torch.einsum('bni,bij->bnj', s, adj)
        # adj_pool = torch.einsum('bnj,bmj->bnm', adj_pool, s)

        # 修正后的正确代码 (使用标准矩阵乘法):
        # 实现 A_pooled = S^T * A * S
        s_t = s.transpose(1, 2)  # s_t shape: (batch, clusters, nodes)

        # (S^T * A)
        tmp_adj = torch.matmul(s_t, adj)  # shape: (batch, clusters, nodes)

        # (S^T * A) * S
        adj_pool = torch.matmul(tmp_adj, s)  # shape: (batch, clusters, clusters)

        # ^^^ --- 修正结束 --- ^^^

        mc_loss = _mincut_loss(s, adj)
        o_loss = _orthogonal_loss(s)

        return x_pool, adj_pool, mc_loss, o_loss,s