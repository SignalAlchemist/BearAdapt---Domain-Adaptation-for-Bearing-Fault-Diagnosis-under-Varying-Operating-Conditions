import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from torch.utils.data import Dataset, DataLoader
import torch.optim as optim
import copy
import os
from collections import deque
from net.resnet import ResNet18_1D_Backbone
from datasets.hdu import create_domain_datasets
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from sklearn.metrics import confusion_matrix, classification_report
from sklearn.manifold import TSNE
import pandas as pd
from datetime import datetime
import matplotlib

matplotlib.use('Agg')  # 使用非交互式后端
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False  # 解决负号显示问题

# 3. 动量编码器
class MomentumEncoder(nn.Module):
    def __init__(self, base_encoder, momentum=0.999):
        super().__init__()
        self.momentum = momentum
        self.encoder_q = base_encoder
        self.encoder_k = copy.deepcopy(base_encoder)
        
        for param in self.encoder_k.parameters():
            param.requires_grad = False
        self._sync_weights()

    @torch.no_grad()
    def _sync_weights(self):
        for param_q, param_k in zip(self.encoder_q.parameters(), self.encoder_k.parameters()):
            param_k.data.copy_(param_q.data)

    @torch.no_grad()
    def _momentum_update(self):
        for param_q, param_k in zip(self.encoder_q.parameters(), self.encoder_k.parameters()):
            param_k.data = param_k.data * self.momentum + param_q.data * (1. - self.momentum)

    def forward(self, x, use_momentum=False, update_momentum=True):
        if use_momentum:
            with torch.no_grad():
                return self.encoder_k(x)
        else:
            features = self.encoder_q(x)
            if update_momentum and self.training:
                self._momentum_update()
            return features

# 4. 简洁的Memory Bank类
class SimpleMemoryBank:
    def __init__(self, capacity, feature_dim, num_classes):
        self.capacity = capacity
        self.feature_dim = feature_dim
        self.num_classes = num_classes
        
        # 使用deque实现环形缓冲区
        self.features = deque(maxlen=capacity)
        self.labels = deque(maxlen=capacity)

    def __len__(self):
        return len(self.features)

    def enqueue(self, features, labels):
        """批量入队新样本"""
        for feature, label in zip(features, labels):
            self.features.append(feature.detach().cpu())
            self.labels.append(label.cpu())

    def sample_recent(self, max_samples=128, recent_ratio=0.6):
        """优先采样新加入的样本"""
        if len(self.features) == 0:
            return None, None
        
        # 直接利用deque特性：新样本在右侧
        n_recent = int(len(self.features) * recent_ratio)
        recent_start = max(0, len(self.features) - n_recent)
        
        # 取最近的部分样本
        recent_features = list(self.features)[recent_start:]
        recent_labels = list(self.labels)[recent_start:]
        
        if not recent_features:
            return None, None
            
        features = torch.stack(recent_features)
        labels = torch.stack(recent_labels)
        
        # 控制总样本数
        if len(features) > max_samples:
            indices = torch.randperm(len(features))[:max_samples]
            return features[indices], labels[indices]
        
        return features, labels

    def get_class_samples(self, class_idx, max_samples=16, recent_ratio=0.6):
        """获取指定类别的样本，优先新样本"""
        if len(self.features) == 0:
            return None, None
        
        features = torch.stack(list(self.features))
        labels = torch.stack(list(self.labels))
        
        mask = labels == class_idx
        if not mask.any():
            return None, None
            
        class_features = features[mask]
        class_labels = labels[mask]
        
        n_samples = min(len(class_features), max_samples)
        if n_samples == 0:
            return None, None
        
        # 优先取最新样本（deque右侧）
        n_recent = max(1, int(n_samples * recent_ratio))
        recent_features = class_features[-n_recent:]
        recent_labels = class_labels[-n_recent:]
        
        # 如果需要更多样本，从前面补充
        if n_recent < n_samples:
            remaining = n_samples - n_recent
            old_features = class_features[:-n_recent][:remaining] if len(class_features) > n_recent else class_features[:remaining]
            old_labels = class_labels[:-n_recent][:remaining] if len(class_labels) > n_recent else class_labels[:remaining]
            
            return torch.cat([old_features, recent_features]), torch.cat([old_labels, recent_labels])
        
        return recent_features[:n_samples], recent_labels[:n_samples]

# 5. 损失函数 - 简化输入
class ConditionalMMDLoss(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.num_classes = num_classes

    def forward(self, source_memory_bank, target_memory_bank):
        """
        计算条件MMD损失，直接从Memory Bank获取样本
        """
        if source_memory_bank is None or target_memory_bank is None:
            return torch.tensor(0.0)
        
        loss, count = 0.0, 0
        
        for class_idx in range(self.num_classes):
            # 从两个Memory Bank获取同类样本
            source_features, source_labels = source_memory_bank.get_class_samples(class_idx)
            target_features, target_labels = target_memory_bank.get_class_samples(class_idx)
            
            if source_features is None or target_features is None:
                continue
                
            # 采样控制计算量
            n_samples = min(16, len(source_features), len(target_features))
            if n_samples > 0:
                source_idx = torch.randperm(len(source_features))[:n_samples]
                target_idx = torch.randperm(len(target_features))[:n_samples]
                
                mmd_loss = self.compute_mmd(source_features[source_idx], target_features[target_idx])
                loss += mmd_loss
                count += 1
        
        return loss / count if count > 0 else torch.tensor(0.0)

    def compute_mmd(self, x, y):
        def gaussian_kernel(a, b, sigma=1.0):
            a_size, b_size, dim = a.size(0), b.size(0), a.size(1)
            a = a.unsqueeze(1).expand(a_size, b_size, dim)
            b = b.unsqueeze(0).expand(a_size, b_size, dim)
            return torch.exp(-((a - b) ** 2).mean(2) / sigma)
        
        xx = gaussian_kernel(x, x)
        yy = gaussian_kernel(y, y)
        xy = gaussian_kernel(x, y)
        return xx.mean() + yy.mean() - 2 * xy.mean()

class SupConLoss(nn.Module):
    def __init__(self, temperature=0.07, max_samples=128):
        super().__init__()
        self.temperature = temperature
        self.max_samples = max_samples

    def forward(self, source_memory_bank, target_memory_bank):
        """计算对比损失，直接从Memory Bank获取样本"""
        # 从两个Memory Bank采样
        source_samples = source_memory_bank.sample_recent(self.max_samples//2) if source_memory_bank else (None, None)
        target_samples = target_memory_bank.sample_recent(self.max_samples//2) if target_memory_bank else (None, None)
        
        # 合并所有样本
        all_features, all_labels = [], []
        
        if source_samples[0] is not None:
            all_features.append(source_samples[0])
            all_labels.append(source_samples[1])
        
        if target_samples[0] is not None:
            all_features.append(target_samples[0])
            all_labels.append(target_samples[1])
        
        if not all_features:
            return torch.tensor(0.0)
        
        features = torch.cat(all_features, dim=0)
        labels = torch.cat(all_labels, dim=0)
        
        # 采样控制
        if len(features) > self.max_samples:
            indices = torch.randperm(len(features))[:self.max_samples]
            features, labels = features[indices], labels[indices]
        
        # 计算对比损失
        features = F.normalize(features, dim=1)
        sim_matrix = torch.mm(features, features.t()) / self.temperature
        
        labels = labels.view(-1, 1)
        mask = torch.eq(labels, labels.t()).float()
        mask = mask * (1 - torch.eye(len(mask), device=mask.device))
        
        exp_sim = torch.exp(sim_matrix) * (1 - torch.eye(len(sim_matrix), device=sim_matrix.device))
        log_prob = sim_matrix - torch.log(exp_sim.sum(1, keepdim=True) + 1e-8)
        
        mean_log_prob = (mask * log_prob).sum(1) / mask.sum(1).clamp(min=1.0)
        return -mean_log_prob.mean()

# 6. 域适应训练器 - 简化版
class DomainAdaptationTrainer:
    def __init__(self, num_classes=10, memory_capacity=1000, momentum=0.999):
        self.num_classes = num_classes
        
        # 模型
        base_encoder = ResNet18_1D_Backbone(input_channels=1)
        self.feature_dim = base_encoder.output_dim
        self.momentum_encoder = MomentumEncoder(base_encoder, momentum)
        self.classifier = nn.Linear(self.feature_dim, num_classes)

        # self.classifier = nn.Sequential(
        #     # 第一层: 输入特征 -> 隐藏特征1
        #     nn.Linear(self.feature_dim, 512),
        #     nn.ReLU(inplace=True),        # 激活函数引入非线性
        #     nn.Dropout(p=0.5),            # 可选：丢弃层，防止过拟合

        #     # 第二层: 隐藏特征1 -> 隐藏特征2
        #     nn.Linear(512, 256),
        #     nn.ReLU(inplace=True),
        #     nn.Dropout(p=0.5),            # 可选

        #     # 第三层 (输出层): 隐藏特征2 -> 类别输出
        #     nn.Linear(256, num_classes)
        #     # 注意：通常最后一层不需要激活函数（如ReLU），
        #     # 因为损失函数（如CrossEntropyLoss）已经包含了Softmax或LogSoftmax。
        # )
        
        # 两个独立的Memory Bank
        self.source_memory_bank = SimpleMemoryBank(memory_capacity, self.feature_dim, num_classes)
        self.target_memory_bank = SimpleMemoryBank(memory_capacity, self.feature_dim, num_classes)
        
        # 损失函数
        self.ce_loss = nn.CrossEntropyLoss()
        self.supcon_loss = SupConLoss()
        self.mmd_loss = ConditionalMMDLoss(num_classes)
        
        # 优化器
        self.optimizer = optim.Adam(
            list(self.momentum_encoder.encoder_q.parameters()) + 
            list(self.classifier.parameters()), 
            lr=0.001, weight_decay=1e-4
        )
        
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        # 训练历史记录
        self.training_history = {
            'epoch': [],
            'source_test_acc': [],
            'target_train_acc': [],
            'target_test_acc': [],
            'total_loss': [],
            'ce_loss': [],
            'supcon_loss': [],
            'mmd_loss': [],
            'confident_ratio': []
        }
        
        self.best_target_acc = 0.0
        self.best_model_state = None

        self.to_device()

    def to_device(self):
        self.momentum_encoder.to(self.device)
        self.classifier.to(self.device)

    def load_pretrained_encoder(self, pretrained_path):
        if os.path.exists(pretrained_path):
            self.momentum_encoder.encoder_q.load_state_dict(torch.load(pretrained_path, map_location=self.device))
            self.momentum_encoder._sync_weights()
            print("Successfully loaded pretrained encoder weights!")
            return True
        else:
            print(f"Warning: Pretrained weights not found at {pretrained_path}")
            return False

    def initialize_memory_banks(self, source_loader, target_loader):
        """初始化两个Memory Bank"""
        print("Initializing Memory Banks...")
        self.momentum_encoder.encoder_q.eval()
        self.classifier.eval()
        
        # 源域Memory Bank初始化
        with torch.no_grad():
            for source_data, source_labels in source_loader:
                source_data, source_labels = source_data.to(self.device), source_labels.to(self.device)
                source_features = self.momentum_encoder(source_data, use_momentum=True)
                self.source_memory_bank.enqueue(source_features, source_labels)
        
        # 目标域Memory Bank初始化（仅高置信度）
        with torch.no_grad():
            for target_data, _ in target_loader:
                target_data = target_data.to(self.device)
                target_features = self.momentum_encoder(target_data, use_momentum=True)
                target_outputs = self.classifier(target_features)
                target_probs = F.softmax(target_outputs, dim=1)
                max_probs, target_pseudo_labels = torch.max(target_probs, 1)
                
                # 只保留高置信度样本
                confident_mask = max_probs > 0.95
                if confident_mask.any():
                    confident_features = target_features[confident_mask]
                    confident_labels = target_pseudo_labels[confident_mask]
                    self.target_memory_bank.enqueue(confident_features, confident_labels)
        
        print(f"Source Memory Bank: {len(self.source_memory_bank)} samples")
        print(f"Target Memory Bank: {len(self.target_memory_bank)} samples")

    def _evaluate(self, data_loader):
        """在给定数据加载器上评估模型准确率"""
        self.momentum_encoder.encoder_q.eval()
        self.classifier.eval()
        
        correct, total = 0, 0
        
        with torch.no_grad():
            for data, labels in data_loader:
                data, labels = data.to(self.device), labels.to(self.device)
                features = self.momentum_encoder(data, use_momentum=False, update_momentum=False)
                outputs = self.classifier(features)
                correct += (outputs.argmax(1) == labels).sum().item()
                total += len(labels)
        
        accuracy = correct / total if total > 0 else 0
        return accuracy

    def adaptation_training(self, source_loader, source_test_loader, target_train_loader, epochs=20, target_accuracy=0.9):
        """适应性训练阶段"""
        print("Starting adaptation training...")
        
        for epoch in range(epochs):
            # 训练阶段
            self.momentum_encoder.encoder_q.train()
            self.classifier.train()
            total_loss, correct, total = 0, 0, 0
            
            for source_data, source_labels in source_loader:
                source_data, source_labels = source_data.to(self.device), source_labels.to(self.device)
                
                self.optimizer.zero_grad()
                features = self.momentum_encoder(source_data, use_momentum=False, update_momentum=False)
                outputs = self.classifier(features)
                
                loss = self.ce_loss(outputs, source_labels)
                loss.backward()
                self.optimizer.step()
                
                total_loss += loss.item()
                correct += (outputs.argmax(1) == source_labels).sum().item()
                total += len(source_labels)
            
            train_accuracy = correct / total
            print(f'Adaptation Epoch {epoch+1}, Loss: {total_loss/len(source_loader):.4f}, Train Accuracy: {train_accuracy:.3f}')
            
            # 验证阶段
            source_test_accuracy = self._evaluate(source_test_loader)
            target_train_accuracy = self._evaluate(target_train_loader)
            
            print(f'Source Test Accuracy: {source_test_accuracy:.3f}, Target Train Accuracy: {target_train_accuracy:.3f}')
            
            if source_test_accuracy >= target_accuracy:
                print(f"Reached target accuracy {target_accuracy} on source test set")
                self.momentum_encoder._sync_weights()
                break
        
        return source_test_accuracy, target_train_accuracy

    def adaptation_training_v2(self, source_loader, source_test_loader, target_train_loader, epochs=20, target_accuracy=0.9):
        """适应性训练阶段 - 只训练分类器"""
        print("Starting adaptation training (classifier only)...")
        
        # 冻结 momentum_encoder.encoder_q 的参数
        for param in self.momentum_encoder.encoder_q.parameters():
            param.requires_grad = False
        
        # 只优化分类器参数
        classifier_optimizer = torch.optim.Adam(self.classifier.parameters(), lr=0.001)
        
        for epoch in range(epochs):
            # 训练阶段
            self.momentum_encoder.encoder_q.eval()  # 设置为评估模式
            self.classifier.train()
            total_loss, correct, total = 0, 0, 0
            
            for source_data, source_labels in source_loader:
                source_data, source_labels = source_data.to(self.device), source_labels.to(self.device)
                
                classifier_optimizer.zero_grad()
                
                # 前向传播（encoder_q 被冻结）
                with torch.no_grad():
                    features = self.momentum_encoder(source_data, use_momentum=False, update_momentum=False)
                
                outputs = self.classifier(features)
                
                loss = self.ce_loss(outputs, source_labels)
                loss.backward()
                classifier_optimizer.step()
                
                total_loss += loss.item()
                correct += (outputs.argmax(1) == source_labels).sum().item()
                total += len(source_labels)
            
            train_accuracy = correct / total
            print(f'Adaptation Epoch {epoch+1}, Loss: {total_loss/len(source_loader):.4f}, Train Accuracy: {train_accuracy:.3f}')
            
            # 验证阶段
            source_test_accuracy = self._evaluate(source_test_loader)
            target_train_accuracy = self._evaluate(target_train_loader)
            
            print(f'Source Test Accuracy: {source_test_accuracy:.3f}, Target Train Accuracy: {target_train_accuracy:.3f}')
            
            if source_test_accuracy >= target_accuracy:
                print(f"Reached target accuracy {target_accuracy} on source test set")
                self.momentum_encoder._sync_weights()
                break
        
        # 训练结束后解冻 encoder_q 参数（为后续主训练做准备）
        for param in self.momentum_encoder.encoder_q.parameters():
            param.requires_grad = True
        
        return source_test_accuracy, target_train_accuracy


    def main_training(self, source_loader, source_test_loader, target_loader, target_test_loader, epochs=100):
        """主训练阶段"""
        print("Starting main training...")
        
        # 初始化Memory Banks
        self.initialize_memory_banks(source_loader, target_loader)
        
        for epoch in range(epochs):
            print(f"\n=== Epoch {epoch+1}/{epochs} ===")
            self._train_epoch(source_loader, target_loader, epoch, epochs)
            # 验证阶段
            source_test_accuracy = self._evaluate(source_test_loader)
            target_train_accuracy = self._evaluate(target_loader)
            target_test_accuracy = self._evaluate(target_test_loader)
            
            print(f'Source Test Accuracy: {source_test_accuracy:.3f}, Target Train Accuracy: {target_train_accuracy:.3f}, Target Test Accuracy: {target_test_accuracy:.3f}')            

    def _train_epoch(self, source_loader, target_loader, epoch, total_epochs):
        """训练一个epoch"""
        self.momentum_encoder.encoder_q.train()
        self.classifier.train()
        
        total_loss, ce_loss_total, supcon_loss_total, mmd_loss_total = 0, 0, 0, 0
        batch_count = 0

        # 动态权重计算
        progress = epoch / total_epochs  # 训练进度 [0, 1]
        
        # 方案1: 线性调整
        alpha = max(0.1, 0.3 * (1 - progress))  # 条件对齐权重从0.3线性下降到0.1
        beta = min(0.3, 0.1 + 0.3 * progress)   # 对比损失权重从0.1线性上升到0.3

        print(f'Epoch {epoch+1} - Loss Weights: alpha(MMD)={alpha:.2f}, beta(SupCon)={beta:.2f}')
        
        for (source_data, source_labels), (target_data, _) in zip(source_loader, target_loader):
            source_data, source_labels = source_data.to(self.device), source_labels.to(self.device)
            target_data = target_data.to(self.device)
            
            self.optimizer.zero_grad()
            
            # 1. 提取特征
            source_features = self.momentum_encoder(source_data, use_momentum=False, update_momentum=True)
            target_features = self.momentum_encoder(target_data, use_momentum=False, update_momentum=True)
            
            # 2. 分类预测
            source_outputs = self.classifier(source_features)
            target_outputs = self.classifier(target_features)
            
            # 3. 目标域伪标签（当前batch，仅高置信度）
            target_probs = F.softmax(target_outputs, dim=1)
            target_max_probs, target_pseudo_labels = torch.max(target_probs, 1)
            confident_mask = target_max_probs > 0.95
            
            # 4. 分类损失计算（源域 + 高置信度目标域）
            ce_loss_source = self.ce_loss(source_outputs, source_labels)
            
            # 高置信度目标域样本的分类损失
            ce_loss_target = torch.tensor(0.0).to(self.device)
            confident_count = confident_mask.sum().item()
            
            if confident_count > 0:
                confident_target_outputs = target_outputs[confident_mask]
                confident_target_labels = target_pseudo_labels[confident_mask]
                ce_loss_target = self.ce_loss(confident_target_outputs, confident_target_labels)
            
            # 总分类损失 = 源域分类损失 + 目标域分类损失
            ce_loss = ce_loss_source + ce_loss_target
            
            # 5. 高频更新：将当前batch数据存入Memory Bank
            with torch.no_grad():
                # 源域样本入队
                stable_source_features = self.momentum_encoder(source_data, use_momentum=True)
                self.source_memory_bank.enqueue(stable_source_features, source_labels)
                
                # 目标域样本入队（仅高置信度）
                if confident_mask.any():
                    stable_target_features = self.momentum_encoder(target_data, use_momentum=True)
                    confident_stable_features = stable_target_features[confident_mask]
                    confident_stable_labels = target_pseudo_labels[confident_mask]
                    self.target_memory_bank.enqueue(confident_stable_features, confident_stable_labels)
            
            # 6. 从Memory Bank获取样本计算损失
            supcon_loss = self.supcon_loss(self.source_memory_bank, self.target_memory_bank)
            mmd_loss = self.mmd_loss(self.source_memory_bank, self.target_memory_bank)
            
            # 7. 总损失和反向传播
            loss = ce_loss + alpha * mmd_loss + beta * supcon_loss
            loss.backward()
            self.optimizer.step()
            
            # 记录损失
            total_loss += loss.item()
            ce_loss_total += ce_loss.item()
            supcon_loss_total += supcon_loss.item()
            mmd_loss_total += mmd_loss.item()
            batch_count += 1
            
            if batch_count % 10 == 0:
                print(f'Batch {batch_count}, Loss: {loss.item():.4f}, '
                      f'Confident Targets: {confident_mask.sum().item()}/{len(target_data)}')
        
        print(f'Epoch {epoch+1} - Total Loss: {total_loss/batch_count:.4f}, '
              f'CE: {ce_loss_total/batch_count:.4f}, '
              f'SupCon: {supcon_loss_total/batch_count:.4f}, '
              f'MMD: {mmd_loss_total/batch_count:.4f}')
        print(f'Memory Banks - Source: {len(self.source_memory_bank)}, Target: {len(self.target_memory_bank)}')

    def main_training_with_visualization(self, source_loader, source_test_loader, target_loader, 
                                       target_test_loader, class_names, epochs=100, save_dir='./results'):
        """带可视化的主训练阶段"""
        print("Starting main training with visualization...")
        
        # 创建保存目录
        import os
        os.makedirs(save_dir, exist_ok=True)
        
        # 初始化Memory Banks
        self.initialize_memory_banks(source_loader, target_loader)
        
        for epoch in range(epochs):
            print(f"\n=== Epoch {epoch+1}/{epochs} ===")
            
            # 训练一个epoch并获取损失信息
            epoch_losses = self._train_epoch_with_visualization(source_loader, target_loader, epoch, epochs)
            
            # 验证阶段
            source_test_accuracy = self._evaluate(source_test_loader)
            target_train_accuracy = self._evaluate(target_loader)
            target_test_accuracy = self._evaluate(target_test_loader)
            
            print(f'Source Test Accuracy: {source_test_accuracy:.3f}, '
                  f'Target Train Accuracy: {target_train_accuracy:.3f}, '
                  f'Target Test Accuracy: {target_test_accuracy:.3f}')
            
            # 保存最佳模型
            if target_test_accuracy > self.best_target_acc:
                self.best_target_acc = target_test_accuracy
                self.best_model_state = {
                    'momentum_encoder': copy.deepcopy(self.momentum_encoder.state_dict()),
                    'classifier': copy.deepcopy(self.classifier.state_dict()),
                    'epoch': epoch
                }
                print(f'New best target accuracy: {self.best_target_acc:.3f}')
            
            # 更新历史记录
            self.training_history['epoch'].append(epoch + 1)
            self.training_history['source_test_acc'].append(source_test_accuracy)
            self.training_history['target_train_acc'].append(target_train_accuracy)
            self.training_history['target_test_acc'].append(target_test_accuracy)
            self.training_history['total_loss'].append(epoch_losses['total_loss'])
            self.training_history['ce_loss'].append(epoch_losses['ce_loss'])
            self.training_history['supcon_loss'].append(epoch_losses['supcon_loss'])
            self.training_history['mmd_loss'].append(epoch_losses['mmd_loss'])
            self.training_history['confident_ratio'].append(epoch_losses['confident_ratio'])
        
        # 训练完成后进行可视化
        print("\n=== Generating Visualizations ===")
        
        # 1. 绘制学习曲线
        self._plot_learning_curves(save_dir)
        
        # 2. 加载最佳模型进行最终评估
        if self.best_model_state:
            print(f"Loading best model from epoch {self.best_model_state['epoch'] + 1}")
            self.momentum_encoder.load_state_dict(self.best_model_state['momentum_encoder'])
            self.classifier.load_state_dict(self.best_model_state['classifier'])
        
        # 3. 绘制混淆矩阵
        print("\n--- Target Domain Confusion Matrix (Best Model) ---")
        self._plot_confusion_matrix(target_test_loader, class_names, 
                                  'Target Domain Confusion Matrix - Best Model', save_dir)
        
        print("\n--- Source Domain Confusion Matrix ---")
        self._plot_confusion_matrix(source_test_loader, class_names,
                                  'Source Domain Confusion Matrix', save_dir)
        
        # 4. 绘制t-SNE可视化
        print("\n--- Domain Feature Visualization ---")
        self._plot_tsne_comparison(source_test_loader, target_test_loader, 
                                 class_names, 'Domain Adaptation Feature Space', save_dir)
        
        # 保存训练历史
        self._save_training_history(save_dir)
        
        return self.best_target_acc

    def _train_epoch_with_visualization(self, source_loader, target_loader, epoch, total_epochs):
        """训练一个epoch并返回损失信息（用于可视化）"""
        self.momentum_encoder.encoder_q.train()
        self.classifier.train()
        
        total_loss, ce_loss_total, supcon_loss_total, mmd_loss_total = 0, 0, 0, 0
        batch_count = 0
        total_confident_targets = 0
        total_target_samples = 0

        # 动态权重计算
        progress = epoch / total_epochs
        alpha = max(0.2, 0.6 * (1 - progress))
        beta = min(0.6, 0.2 + 0.6 * progress)

        print(f'Epoch {epoch+1} - Loss Weights: alpha(MMD)={alpha:.2f}, beta(SupCon)={beta:.2f}')
        
        for (source_data, source_labels), (target_data, _) in zip(source_loader, target_loader):
            source_data, source_labels = source_data.to(self.device), source_labels.to(self.device)
            target_data = target_data.to(self.device)
            
            self.optimizer.zero_grad()
            
            # 前向传播和损失计算
            source_features = self.momentum_encoder(source_data, use_momentum=False, update_momentum=True)
            target_features = self.momentum_encoder(target_data, use_momentum=False, update_momentum=True)
            
            source_outputs = self.classifier(source_features)
            target_outputs = self.classifier(target_features)
            
            target_probs = F.softmax(target_outputs, dim=1)
            target_max_probs, target_pseudo_labels = torch.max(target_probs, 1)
            confident_mask = target_max_probs > 0.95
            
            ce_loss_source = self.ce_loss(source_outputs, source_labels)
            ce_loss_target = torch.tensor(0.0).to(self.device)
            
            confident_count = confident_mask.sum().item()
            if confident_count > 0:
                confident_target_outputs = target_outputs[confident_mask]
                confident_target_labels = target_pseudo_labels[confident_mask]
                ce_loss_target = self.ce_loss(confident_target_outputs, confident_target_labels)
            
            ce_loss = ce_loss_source + ce_loss_target
            
            # Memory Bank更新
            with torch.no_grad():
                stable_source_features = self.momentum_encoder(source_data, use_momentum=True)
                self.source_memory_bank.enqueue(stable_source_features, source_labels)
                
                if confident_mask.any():
                    stable_target_features = self.momentum_encoder(target_data, use_momentum=True)
                    confident_stable_features = stable_target_features[confident_mask]
                    confident_stable_labels = target_pseudo_labels[confident_mask]
                    self.target_memory_bank.enqueue(confident_stable_features, confident_stable_labels)
            
            supcon_loss = self.supcon_loss(self.source_memory_bank, self.target_memory_bank)
            mmd_loss = self.mmd_loss(self.source_memory_bank, self.target_memory_bank)
            
            loss = ce_loss + alpha * mmd_loss + beta * supcon_loss
            loss.backward()
            self.optimizer.step()
            
            # 记录统计信息
            total_loss += loss.item()
            ce_loss_total += ce_loss.item()
            supcon_loss_total += supcon_loss.item()
            mmd_loss_total += mmd_loss.item()
            total_confident_targets += confident_count
            total_target_samples += len(target_data)
            batch_count += 1
            
            if batch_count % 10 == 0:
                print(f'Batch {batch_count}, Loss: {loss.item():.4f}, '
                      f'Confident Targets: {confident_count}/{len(target_data)}')
    
        confident_ratio = total_confident_targets / total_target_samples if total_target_samples > 0 else 0
        
        print(f'Epoch {epoch+1} - Total Loss: {total_loss/batch_count:.4f}, '
              f'CE: {ce_loss_total/batch_count:.4f}, '
              f'SupCon: {supcon_loss_total/batch_count:.4f}, '
              f'MMD: {mmd_loss_total/batch_count:.4f}, '
              f'Confident Ratio: {confident_ratio:.3f}')
        
        return {
            'total_loss': total_loss / batch_count,
            'ce_loss': ce_loss_total / batch_count,
            'supcon_loss': supcon_loss_total / batch_count,
            'mmd_loss': mmd_loss_total / batch_count,
            'confident_ratio': confident_ratio
        }

    def _plot_learning_curves(self, save_dir):
        """绘制学习曲线"""
        fig, axes = plt.subplots(2, 3, figsize=(18, 10))
        epochs = self.training_history['epoch']
        
        # 准确率曲线
        axes[0,0].plot(epochs, self.training_history['source_test_acc'], 'b-', label='Source Test', linewidth=2)
        axes[0,0].plot(epochs, self.training_history['target_train_acc'], 'g-', label='Target Train', linewidth=2)
        axes[0,0].plot(epochs, self.training_history['target_test_acc'], 'r-', label='Target Test', linewidth=2)
        axes[0,0].set_xlabel('Epoch')
        axes[0,0].set_ylabel('Accuracy')
        axes[0,0].set_title('Accuracy Curves')
        axes[0,0].legend()
        axes[0,0].grid(True, alpha=0.3)
        
        # 损失曲线
        axes[0,1].plot(epochs, self.training_history['total_loss'], 'k-', label='Total Loss', linewidth=2)
        axes[0,1].plot(epochs, self.training_history['ce_loss'], 'b-', label='CE Loss', linewidth=2)
        axes[0,1].plot(epochs, self.training_history['supcon_loss'], 'g-', label='SupCon Loss', linewidth=2)
        axes[0,1].plot(epochs, self.training_history['mmd_loss'], 'r-', label='MMD Loss', linewidth=2)
        axes[0,1].set_xlabel('Epoch')
        axes[0,1].set_ylabel('Loss')
        axes[0,1].set_title('Loss Curves')
        axes[0,1].legend()
        axes[0,1].grid(True, alpha=0.3)
        
        # 高置信度比例
        axes[0,2].plot(epochs, self.training_history['confident_ratio'], 'purple', linewidth=2)
        axes[0,2].set_xlabel('Epoch')
        axes[0,2].set_ylabel('Confident Ratio')
        axes[0,2].set_title('High Confidence Target Samples Ratio')
        axes[0,2].grid(True, alpha=0.3)
        
        # 源域vs目标域准确率对比
        axes[1,0].plot(epochs, self.training_history['source_test_acc'], 'b-', label='Source', linewidth=2)
        axes[1,0].plot(epochs, self.training_history['target_test_acc'], 'r-', label='Target', linewidth=2)
        axes[1,0].set_xlabel('Epoch')
        axes[1,0].set_ylabel('Accuracy')
        axes[1,0].set_title('Source vs Target Test Accuracy')
        axes[1,0].legend()
        axes[1,0].grid(True, alpha=0.3)
        
        # 域适应差距
        domain_gap = [s - t for s, t in zip(self.training_history['source_test_acc'], self.training_history['target_test_acc'])]
        axes[1,1].plot(epochs, domain_gap, 'orange', linewidth=2)
        axes[1,1].set_xlabel('Epoch')
        axes[1,1].set_ylabel('Accuracy Gap')
        axes[1,1].set_title('Domain Gap (Source - Target)')
        axes[1,1].grid(True, alpha=0.3)
        
        # 损失权重变化（模拟）
        progress = np.linspace(0, 1, len(epochs))
        alpha_weights = [max(0.1, 0.3 * (1 - p)) for p in progress]
        beta_weights = [min(0.3, 0.1 + 0.3 * p) for p in progress]
        
        axes[1,2].plot(epochs, alpha_weights, 'r-', label='MMD Weight (α)', linewidth=2)
        axes[1,2].plot(epochs, beta_weights, 'g-', label='SupCon Weight (β)', linewidth=2)
        axes[1,2].set_xlabel('Epoch')
        axes[1,2].set_ylabel('Weight')
        axes[1,2].set_title('Dynamic Loss Weights')
        axes[1,2].legend()
        axes[1,2].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(f'{save_dir}/learning_curves.png', dpi=300, bbox_inches='tight')
        plt.show()
        
    def _plot_confusion_matrix(self, data_loader, class_names, title, save_dir):
        """绘制混淆矩阵"""
        self.momentum_encoder.encoder_q.eval()
        self.classifier.eval()
        
        all_preds = []
        all_labels = []
        
        with torch.no_grad():
            for data, labels in data_loader:
                data, labels = data.to(self.device), labels.to(self.device)
                features = self.momentum_encoder(data, use_momentum=False, update_momentum=False)
                outputs = self.classifier(features)
                preds = outputs.argmax(1)
                
                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
        
        # 计算混淆矩阵
        cm = confusion_matrix(all_labels, all_preds)
        
        # 绘制热力图
        plt.figure(figsize=(10, 8))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                   xticklabels=class_names, yticklabels=class_names)
        plt.xlabel('Predicted')
        plt.ylabel('True')
        plt.title(title)
        plt.xticks(rotation=45)
        plt.yticks(rotation=0)
        plt.tight_layout()
        plt.savefig(f'{save_dir}/{title.lower().replace(" ", "_")}.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        # 打印分类报告
        print(f"\n{title} - Classification Report:")
        print(classification_report(all_labels, all_preds, target_names=class_names))
        
        return cm
    
    def _plot_tsne_comparison(self, source_loader, target_loader, class_names, title, save_dir):
        """绘制源域和目标域的t-SNE对比图"""
        self.momentum_encoder.encoder_q.eval()
        
        source_features, source_labels, source_domains = [], [], []
        target_features, target_labels, target_domains = [], [], []
        
        # 提取源域特征
        with torch.no_grad():
            for data, labels in source_loader:
                data = data.to(self.device)
                features = self.momentum_encoder(data, use_momentum=False, update_momentum=False)
                source_features.extend(features.cpu().numpy())
                source_labels.extend(labels.numpy())
                source_domains.extend(['Source'] * len(labels))
        
        # 提取目标域特征
        with torch.no_grad():
            for data, labels in target_loader:
                data = data.to(self.device)
                features = self.momentum_encoder(data, use_momentum=False, update_momentum=False)
                target_features.extend(features.cpu().numpy())
                target_labels.extend(labels.numpy())
                target_domains.extend(['Target'] * len(labels))
        
        # 合并数据
        all_features = np.vstack([source_features, target_features])
        all_labels = np.array(source_labels + target_labels)
        all_domains = np.array(source_domains + target_domains)
        
        # t-SNE降维
        print("Performing t-SNE...")
        tsne = TSNE(n_components=2, random_state=42, perplexity=30)
        features_2d = tsne.fit_transform(all_features)
        
        # 创建数据框
        df = pd.DataFrame({
            'x': features_2d[:, 0],
            'y': features_2d[:, 1],
            'label': all_labels,
            'domain': all_domains,
            'class': [class_names[label] for label in all_labels]
        })
        
        # 设置颜色和标记
        colors = plt.cm.Set3(np.linspace(0, 1, len(class_names)))  # 使用Set3色系，支持多个类别
        markers = {'Source': 'o', 'Target': '^'}  # 源域圆形，目标域三角形
        
        # 绘制t-SNE图
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(20, 8))
        
        # 子图1：按类别和域着色
        for class_idx, class_name in enumerate(class_names):
            # 源域数据
            source_mask = (df['label'] == class_idx) & (df['domain'] == 'Source')
            if source_mask.any():
                ax1.scatter(df[source_mask]['x'], df[source_mask]['y'], 
                        c=[colors[class_idx]], marker='o', 
                        label=f'{class_name} (Source)', alpha=0.7, s=50, edgecolors='w', linewidth=0.5)
            
            # 目标域数据
            target_mask = (df['label'] == class_idx) & (df['domain'] == 'Target')
            if target_mask.any():
                ax1.scatter(df[target_mask]['x'], df[target_mask]['y'], 
                        c=[colors[class_idx]], marker='^', 
                        label=f'{class_name} (Target)', alpha=0.7, s=50, edgecolors='w', linewidth=0.5)
        
        ax1.set_title(f'{title} - By Class and Domain', fontsize=14, fontweight='bold')
        ax1.set_xlabel('t-SNE Dimension 1')
        ax1.set_ylabel('t-SNE Dimension 2')
        ax1.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=8)
        ax1.grid(True, alpha=0.3)
        
        # 子图2：按域着色（所有类别合并）
        domain_colors = {'Source': 'blue', 'Target': 'red'}
        
        # 源域所有数据点
        source_mask = df['domain'] == 'Source'
        ax2.scatter(df[source_mask]['x'], df[source_mask]['y'], 
                c=domain_colors['Source'], marker='o', 
                label='Source Domain', alpha=0.6, s=40, edgecolors='w', linewidth=0.5)
        
        # 目标域所有数据点
        target_mask = df['domain'] == 'Target'
        ax2.scatter(df[target_mask]['x'], df[target_mask]['y'], 
                c=domain_colors['Target'], marker='^', 
                label='Target Domain', alpha=0.6, s=40, edgecolors='w', linewidth=0.5)
        
        ax2.set_title(f'{title} - By Domain Only', fontsize=14, fontweight='bold')
        ax2.set_xlabel('t-SNE Dimension 1')
        ax2.set_ylabel('t-SNE Dimension 2')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(f'{save_dir}/tsne_comparison.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        # 打印统计信息
        print(f"\nTSNE Visualization Statistics:")
        print(f"Total samples: {len(df)}")
        print(f"Source domain samples: {len(df[df['domain'] == 'Source'])}")
        print(f"Target domain samples: {len(df[df['domain'] == 'Target'])}")
        
        for class_idx, class_name in enumerate(class_names):
            source_count = len(df[(df['label'] == class_idx) & (df['domain'] == 'Source')])
            target_count = len(df[(df['label'] == class_idx) & (df['domain'] == 'Target')])
            print(f"Class {class_name}: Source={source_count}, Target={target_count}")
        
        return df

    def _save_training_history(self, save_dir):
        """保存训练历史到CSV文件"""
        df = pd.DataFrame(self.training_history)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        df.to_csv(f'{save_dir}/training_history_{timestamp}.csv', index=False)
        print(f"Training history saved to {save_dir}/training_history_{timestamp}.csv")




def complete_training_workflow():
    """完整训练流程"""
    print("=== 完整域适应训练流程 ===")
    
    # 初始化训练器
    trainer = DomainAdaptationTrainer(num_classes=10)
    
    # 加载预训练权重
    # trainer.load_pretrained_encoder('pretrained_encoder.pth')
    
    # 适应性训练
    # trainer.adaptation_training(source_loader, epochs=20, target_accuracy=0.9)
    
    # 主训练
    # trainer.main_training(source_loader, target_loader, epochs=100)
    
    print("训练流程完成！")

if __name__ == "__main__":
    # 配置参数
    base_path = "D:\\HDU BEARING DATASET"
    fault_classes = [
        "1 Normal", "2 IF", "3 OF", "4 BF", "5 CF",
        "6 IF&OF", "7 IF&BF", "8 IF&CF", "9 OF&BF", "A IF&OF&BF"
    ]
    source_condition = "rpm400_f600"
    target_condition = "rpm1200_f600"

    # source_condition = "rpm1000_f0"
    # target_condition = "rpm1000_f1200"

    try:
        # 创建源域和目标域数据集
        (source_train_loader, source_test_loader, 
         target_train_loader, target_test_loader, 
         label_mapping) = create_domain_datasets(
            base_path=base_path,
            fault_classes=fault_classes,
            source_condition=source_condition,
            target_condition=target_condition,
            batch_size=32,
            train_ratio=0.7,           # 源域训练集比例
            target_train_ratio=0.7,    # 目标域训练集比例（用于域适应）
            downsample_ratio=1,        # 不下采样
            window_size=1024,
            overlap=512,
            noise_std=0.01,
            target_file_index=0,       # 目标域使用第一个文件
            random_seed=42
        )
               
    except Exception as e:
        print(f"Error: {str(e)}")
        import traceback
        traceback.print_exc()


    # 初始化训练器
    trainer = DomainAdaptationTrainer(num_classes=len(label_mapping), memory_capacity=1000)

    # 加载预训练权重
    trainer.load_pretrained_encoder('pretrained_hust_just_encoder.pth')
    
    # 适应性训练
    trainer.adaptation_training(source_train_loader, source_test_loader, target_train_loader, epochs=20, target_accuracy=0.9)

    # 适应性训练_只训练分类器
    # trainer.adaptation_training_v2(source_train_loader, source_test_loader, target_train_loader, epochs=20, target_accuracy=0.9)

    # 主训练
    # trainer.main_training(source_train_loader, source_test_loader, target_train_loader, target_test_loader, epochs=50)

    # 使用带可视化的主训练
    class_names = list(label_mapping.keys())
    best_target_acc = trainer.main_training_with_visualization(
        source_train_loader, source_test_loader, 
        target_train_loader, target_test_loader,
        class_names=class_names,
        epochs=30,
        save_dir='./training_results'
    )
    
    print(f"\n=== Training Completed ===")
    print(f"Best Target Test Accuracy: {best_target_acc:.3f}")
