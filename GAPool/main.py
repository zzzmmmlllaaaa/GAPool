# file: main.py
import time

import torch
import argparse
from torch_geometric.datasets import TUDataset
from torch_geometric.loader import DataLoader

# 从我们创建的模块中导入
from models import TopKGNN, SAGPoolGNN,MinCutPoolGNN, DMoNPoolGNN # <--- 添加 SAGPoolGNN
from engine import train, test, train_mcut, test_clustering, train_dmon, save_data_to_csv

import numpy as np
from sklearn.model_selection import StratifiedKFold


def main():
    # --- 1. 参数解析 ---
    parser = argparse.ArgumentParser(description='GAPool Experiments')
    parser.add_argument('--dataset', type=str, default='PROTEINS',
                        help='Dataset name (e.g., PROTEINS, ENZYMES, DD, MUTAG)')
    parser.add_argument('--model', type=str, default='DMoN_GAPool',
                        help='Model to run (TopK_Base or TopK_GAPool、SAGPool_Base or SAGPool_GAPool,'
                             'MinCutPool_Base or MinCutPool_GAPool,DMoN_Base or DMoN_GAPool)')
    parser.add_argument('--epochs', type=int, default=200, help='Number of training epochs')
    parser.add_argument('--lr', type=float, default=0.005, help='Learning rate')
    parser.add_argument('--batch_size', type=int, default=64, help='Batch size')
    parser.add_argument('--hidden_channels', type=int, default=64, help='Number of hidden channels')
    parser.add_argument('--seed', type=int, default=42, help='Random seed')
    # vvv --- 添加 GAPool 参数 --- vvv
    parser.add_argument('--gapool_type', type=str, default='CJ', help="GAPool type: 'CJ' or 'DP'")
    parser.add_argument('--gapool_k', type=int, default=2, help="Order K for GAPool filter")
    args = parser.parse_args()

    # ... (环境和数据准备部分不变) ...
    torch.manual_seed(args.seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print("=" * 40)
    print(f"Running Experiment: {args.model} on {args.dataset}")
    print(f"Using device: {device}")
    dataset = TUDataset(root='data', name=args.dataset, use_node_attr=True)

    # --- 4. 训练和评估 (10折交叉验证) ---
    print("\n" + "=" * 40)
    print("Starting 10-Fold Stratified Cross-Validation...")
    print("=" * 40)

    if dataset.y is None:
        y = torch.cat([data.y for data in dataset], dim=0).cpu().numpy()
    else:
        y = dataset.y.cpu().numpy()
    kf = StratifiedKFold(n_splits=10, shuffle=True, random_state=args.seed)
    all_test_accuracies = []
    # --- 3. 初始化一个列表来收集运行时数据 ---
    runtime_data_list = []

    for fold, (train_val_idx, test_idx) in enumerate(kf.split(np.zeros(len(dataset)), y)):
        print(f"\n--- FOLD {fold + 1}/10 ---")
        # --- vvv 核心修改：模型和超参数选择 --- vvv
        is_mcut_model = 'MinCutPool' in args.model
        is_dmon_model = 'DMoN' in args.model

        # 根据论文，为不同模型设置不同的学习率
        lr = 1e-3 if is_mcut_model else 5e-3
        lr = 1e-3 if is_dmon_model else 5e-3
        print(f"Using Learning Rate: {lr}")
        # -- 每一折都重新初始化模型 --

        if args.model == 'TopK_Base':
            model = TopKGNN(
                in_channels=dataset.num_features, hidden_channels=args.hidden_channels,
                out_channels=dataset.num_classes, use_gapool=False,gapool_type=args.gapool_type, gapool_k=args.gapool_k).to(device)
        elif args.model == 'TopK_GAPool':
            model = TopKGNN(
                in_channels=dataset.num_features, hidden_channels=args.hidden_channels,
                out_channels=dataset.num_classes, use_gapool=True,gapool_type=args.gapool_type, gapool_k=args.gapool_k).to(device)
        elif args.model == 'SAGPool_Base':
            model=SAGPoolGNN(
                in_channels=dataset.num_features,hidden_channels=args.hidden_channels,
                out_channels=dataset.num_classes,use_gapool=False,gapool_type=args.gapool_type, gapool_k=args.gapool_k).to(device)
        elif args.model == 'SAGPool_GAPool':
            model = SAGPoolGNN(
                in_channels=dataset.num_features, hidden_channels=args.hidden_channels,
                out_channels=dataset.num_classes, use_gapool=True,gapool_type=args.gapool_type, gapool_k=args.gapool_k).to(device)
            # --- 添加 MinCutPool 的模型实例化 ---
        elif args.model == 'MinCutPool_Base':
            # 需要为 num_clusters 提供值，这里使用经验值，可根据数据集调整
            num_nodes = dataset.data.x.size(0) / len(dataset)
            model = MinCutPoolGNN(dataset.num_features, args.hidden_channels, dataset.num_classes,
                                  num_clusters_1=int(num_nodes * 0.5),  # 假设第一次池化减少一半节点
                                  num_clusters_2=int(num_nodes * 0.25),  # 假设第二次池化再减少一半
                                  use_gapool=False).to(device)
        elif args.model == 'MinCutPool_GAPool':
            num_nodes = dataset.data.x.size(0) / len(dataset)
            model = MinCutPoolGNN(dataset.num_features, args.hidden_channels, dataset.num_classes,
                                  num_clusters_1=int(num_nodes * 0.5),
                                  num_clusters_2=int(num_nodes * 0.25),
                                  use_gapool=True, gapool_type=args.gapool_type, gapool_k=args.gapool_k).to(device)
            # --- 添加 DMoN 的模型实例化 ---
        elif args.model == 'DMoN_Base':
            # 对所有模型使用统一、正确的方法
            avg_nodes_per_graph = dataset._data.num_nodes / len(dataset)
            model = DMoNPoolGNN(dataset.num_features, args.hidden_channels, dataset.num_classes,
                                num_clusters_1=int(avg_nodes_per_graph * 0.5),
                                num_clusters_2=int(avg_nodes_per_graph * 0.25),
                                use_gapool=False).to(device)

        elif args.model == 'DMoN_GAPool':
            # 对所有模型使用统一、正确的方法
            avg_nodes_per_graph = dataset._data.num_nodes / len(dataset)
            model = DMoNPoolGNN(dataset.num_features, args.hidden_channels, dataset.num_classes,
                                num_clusters_1=int(avg_nodes_per_graph * 0.5),
                                num_clusters_2=int(avg_nodes_per_graph * 0.25),
                                use_gapool=True, gapool_type=args.gapool_type, gapool_k=args.gapool_k).to(device)
        else:
            raise ValueError(f"Unknown model: {args.model}")

        # -- 修改优化器：添加 weight_decay --
        optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=5e-4)  # <--- 修改
        criterion = torch.nn.CrossEntropyLoss()

        # ... (数据划分部分不变) ...
        train_val_dataset = dataset[train_val_idx.tolist()]
        test_dataset = dataset[test_idx.tolist()]
        tv_size = len(train_val_dataset)
        train_size = int(tv_size * 8 / 9)
        torch.manual_seed(args.seed)
        shuffled_tv_dataset = train_val_dataset.shuffle()
        train_dataset = shuffled_tv_dataset[:train_size]
        val_dataset = shuffled_tv_dataset[train_size:]
        train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=args.batch_size)
        test_loader = DataLoader(test_dataset, batch_size=args.batch_size)

        # -- 训练循环 (添加早停逻辑) --
        best_val_acc = 0
        fold_test_acc = 0
        patience = 60  # <--- 早停耐心值
        patience_counter = 0
        # 选择正确的训练/测试函数

        if is_mcut_model:
            print("Using MinCutPool train/test engine.")
            train_fn = train_mcut
            test_fn = test_clustering
        elif is_dmon_model:
            print("Using DMoNPool train/test engine.")
            train_fn = train_dmon
            test_fn = test_clustering
        else:
            train_fn = train
            test_fn = test
        # train_fn = train_mcut if is_mcut_model else train
        # test_fn = test_clustering if is_mcut_model else test
        # train_fn = train_dmon if is_dmon_model else train
        # test_fn = test_clustering if is_dmon_model else test

        for epoch in range(1, args.epochs + 1):
            # --- 4. 记录 epoch 开始时间 ---
            start_time = time.time()

            loss = train_fn(model, train_loader, optimizer, criterion, device)
            # vvv --- 这是修正后的代码 --- vvv
            # 使用测试/验证函数来计算验证集上的准确率
            val_acc = test_fn(model, val_loader, device)  # <-- 修正！
            # ^^^ ----------------------- ^^^
            # --- 5. 记录 epoch 结束时间并计算时长 ---
            end_time = time.time()
            epoch_duration = end_time - start_time

            # --- 6. 将数据存入列表 ---
            runtime_data_list.append({
                'dataset': args.dataset,
                'model': args.model,
                'fold': fold + 1,
                'seed': args.seed,
                'epoch': epoch,
                'duration_s': epoch_duration
            })

            if val_acc > best_val_acc:
                best_val_acc = val_acc
                fold_test_acc = test_fn(model, test_loader, device)
                patience_counter = 0  # 重置耐心计数器
            else:
                patience_counter += 1  # 增加耐心计数器

            if epoch % 20 == 0:
                print(
                    f'Epoch: {epoch:03d}, Loss: {loss:.4f}, Val Acc: {val_acc:.4f}, Patience: {patience_counter}/{patience}')

            if patience_counter >= patience:
                print(f"Early stopping at epoch {epoch}!")
                break  # 提前结束循环


        print(
            f"Fold {fold + 1} finished. Best Val Acc: {best_val_acc:.4f}, Corresponding Test Acc: {fold_test_acc:.4f}")
        all_test_accuracies.append(fold_test_acc)
    # --- 7. 在所有 fold 结束后，保存运行时数据 ---
    print("\nSaving runtime data for Figure 1...")
    save_data_to_csv(runtime_data_list, 'runtime_results01.csv')
    print("Runtime data saved to 'runtime_results.csv'")

    # ... (最终结果报告部分不变) ...
    mean_acc = np.mean(all_test_accuracies)
    std_acc = np.std(all_test_accuracies)
    print("\n" + "=" * 40)
    print("       10-FOLD CROSS-VALIDATION RESULTS")
    print("=" * 40)
    print(f"Dataset: {args.dataset}")
    print(f"Model: {args.model}")
    print(f"Final Test Accuracy: {mean_acc:.4f} ± {std_acc:.4f}")
    print("=" * 40)


if __name__ == '__main__':
    main()