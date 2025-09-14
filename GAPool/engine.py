# file: engine.py
import os

import pandas as pd
import torch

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
def test(model, loader, device,diagnostics_list=None):
    model.eval()
    correct = 0
    for data in loader:
        data = data.to(device)
        # 我们需要在 no_grad 之外调用一次 forward pass，
        # 这样模型内部的 self.diagnostics 字典才会被填充。
        # 由于模型处于 eval 模式，这不会计算梯度。
        if diagnostics_list is not None:
            model(data.x, data.edge_index, data.batch)
            if hasattr(model, 'diagnostics') and model.diagnostics:
                diagnostics_list.append(model.diagnostics)
        pred = model(data.x, data.edge_index, data.batch).argmax(dim=1)
        correct += int((pred == data.y).sum())
    return correct / len(loader.dataset)


# ==============================================================================
# vvv --- NEW CODE BLOCK: MinCutPool 的训练和测试引擎 --- vvv
# ==============================================================================

def train_mcut(model, loader, optimizer, criterion, device):
    """
    为 MinCutPool 定制的训练函数。
    总损失 = 分类损失 + MinCut损失 + 正交损失。
    """
    model.train()
    total_loss = 0
    for data in loader:
        data = data.to(device)
        optimizer.zero_grad()

        # MinCutPoolGNN 返回一个元组
        logits, mc_loss, o_loss = model(data.x, data.edge_index, data.batch)

        # 计算分类损失
        classification_loss = criterion(logits, data.y)

        # 按照论文，将辅助损失加入总损失
        loss = classification_loss + mc_loss + o_loss

        loss.backward()
        optimizer.step()
        total_loss += loss.item() * data.num_graphs
    return total_loss / len(loader.dataset)


@torch.no_grad()
def test_clustering(model, loader, device,diagnostics_list=None):
    """
    为 MinCutPool 定制的测试函数。
    在评估时，我们只关心模型的分类预测准确率。
    """
    model.eval()
    correct = 0
    for data in loader:
        data = data.to(device)
        # 我们需要在 no_grad 之外调用一次 forward pass，
        # 这样模型内部的 self.diagnostics 字典才会被填充。
        # 由于模型处于 eval 模式，这不会计算梯度。
        if diagnostics_list is not None:
            model(data.x, data.edge_index, data.batch)
            if hasattr(model, 'diagnostics') and model.diagnostics:
                diagnostics_list.append(model.diagnostics)
        # 只取返回元组的第一个元素 (logits) 来进行预测
        logits, _, _ = model(data.x, data.edge_index, data.batch)
        pred = logits.argmax(dim=1)
        correct += int((pred == data.y).sum())
    return correct / len(loader.dataset)


# ==============================================================================
# vvv --- NEW CODE BLOCK: DMoNPool 的训练引擎 --- vvv
# ==============================================================================
def train_dmon(model, loader, optimizer, criterion, device):
    """
    为 DMoNPool 定制的训练函数。
    总损失 = 分类损失 + Collapse损失 - Modularity损失。
    """
    model.train()
    total_loss = 0
    for data in loader:
        data = data.to(device)
        optimizer.zero_grad()

        # DMoNPoolGNN 返回一个元组
        logits, collapse_loss, modularity_loss = model(data.x, data.edge_index, data.batch)

        classification_loss = criterion(logits, data.y)

        # 按照 DMoN 论文，Modularity loss 需要被最大化，因此从总损失中减去
        loss = classification_loss + collapse_loss - modularity_loss

        loss.backward()
        optimizer.step()
        total_loss += loss.item() * data.num_graphs
    return total_loss / len(loader.dataset)

def save_data_to_csv(data_list, filename):
    """一个通用的函数，将一个字典列表追加到CSV文件中。"""
    df = pd.DataFrame(data_list)
    # 如果文件不存在，就创建它并写入表头；否则，追加数据（不写表头）
    if not os.path.isfile(filename):
        df.to_csv(filename, index=False)
    else:
        df.to_csv(filename, mode='a', header=False, index=False)