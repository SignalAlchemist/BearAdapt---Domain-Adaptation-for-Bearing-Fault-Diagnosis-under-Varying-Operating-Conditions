import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from net.resnet import ResNet18_1D_Backbone
from datasets.just import create_data_loaders
import matplotlib.pyplot as plt

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False  # 解决负号显示问题

def plot_training_history(history, save_path=None):
    """
    绘制训练历史可视化结果
    
    Args:
        history: 训练历史字典，包含train_loss, train_acc, test_loss, test_acc
        save_path: 图片保存路径，如果为None则不保存
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
    
    # 绘制损失曲线
    epochs = range(1, len(history['train_loss']) + 1)
    
    ax1.plot(epochs, history['train_loss'], 'b-', label='Training Loss', linewidth=2)
    ax1.plot(epochs, history['test_loss'], 'r-', label='Test Loss', linewidth=2)
    ax1.set_title('Training and Test Loss')
    ax1.set_xlabel('Epochs')
    ax1.set_ylabel('Loss')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # 绘制准确率曲线
    ax2.plot(epochs, history['train_acc'], 'b-', label='Training Accuracy', linewidth=2)
    ax2.plot(epochs, history['test_acc'], 'r-', label='Test Accuracy', linewidth=2)
    ax2.set_title('Training and Test Accuracy')
    ax2.set_xlabel('Epochs')
    ax2.set_ylabel('Accuracy')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    # 标记最佳测试准确率
    best_epoch = np.argmax(history['test_acc']) + 1
    best_acc = history['test_acc'][best_epoch - 1]
    ax2.axvline(x=best_epoch, color='green', linestyle='--', alpha=0.7, label=f'Best Epoch: {best_epoch}')
    ax2.plot(best_epoch, best_acc, 'go', markersize=8, label=f'Best Acc: {best_acc:.3f}')
    ax2.legend()
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Training history plot saved to {save_path}")
    
    plt.show()
    
    # 打印统计信息
    print("\n" + "="*50)
    print("Training Statistics")
    print("="*50)
    print(f"Final Training Loss: {history['train_loss'][-1]:.4f}")
    print(f"Final Training Accuracy: {history['train_acc'][-1]:.3f}")
    print(f"Final Test Loss: {history['test_loss'][-1]:.4f}")
    print(f"Final Test Accuracy: {history['test_acc'][-1]:.3f}")
    print(f"Best Test Accuracy: {history['best_test_acc']:.3f} at epoch {best_epoch}")
    print(f"Overfitting Gap: {history['train_acc'][-1] - history['test_acc'][-1]:.3f}")



class Pretrainer:
    def __init__(self, num_classes_pretrain):
        self.encoder = ResNet18_1D_Backbone(input_channels=1)
        self.classifier = nn.Linear(self.encoder.output_dim, num_classes_pretrain)
        self.criterion = nn.CrossEntropyLoss()
        self.optimizer = optim.Adam(list(self.encoder.parameters()) + list(self.classifier.parameters()), lr=0.001)
        
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.to_device()

    def to_device(self):
        self.encoder.to(self.device)
        self.classifier.to(self.device)

    def evaluate(self, test_loader):
        """在测试集上评估模型性能"""
        self.encoder.eval()
        self.classifier.eval()
        test_correct, test_total = 0, 0
        test_loss = 0
        
        with torch.no_grad():
            for data, labels in test_loader:
                data, labels = data.to(self.device), labels.to(self.device)
                
                features = self.encoder(data)
                outputs = self.classifier(features)
                loss = self.criterion(outputs, labels)
                
                test_loss += loss.item()
                test_correct += (outputs.argmax(1) == labels).sum().item()
                test_total += len(labels)
        
        test_acc = test_correct / test_total
        avg_test_loss = test_loss / len(test_loader)
        return avg_test_loss, test_acc

    def train(self, train_loader, test_loader, epochs=100, save_path='pretrained_encoder.pth'):
        print("Starting pretraining...")
        
        # 记录训练过程
        train_losses = []
        train_accs = []
        test_losses = []
        test_accs = []
        best_test_acc = 0.0
        
        for epoch in range(epochs):
            # 训练阶段
            self.encoder.train()
            self.classifier.train()
            total_loss, correct, total = 0, 0, 0
            
            for data, labels in train_loader:
                data, labels = data.to(self.device), labels.to(self.device)
                self.optimizer.zero_grad()
                
                features = self.encoder(data)
                outputs = self.classifier(features)
                loss = self.criterion(outputs, labels)
                
                loss.backward()
                self.optimizer.step()
                
                total_loss += loss.item()
                correct += (outputs.argmax(1) == labels).sum().item()
                total += len(labels)
            
            train_acc = correct / total
            avg_train_loss = total_loss / len(train_loader)
            
            # 验证阶段
            avg_test_loss, test_acc = self.evaluate(test_loader)
            
            # 记录指标
            train_losses.append(avg_train_loss)
            train_accs.append(train_acc)
            test_losses.append(avg_test_loss)
            test_accs.append(test_acc)
            
            # 打印训练和验证结果
            print(f'Pretrain Epoch {epoch+1:3d}/{epochs}: '
                  f'Train Loss: {avg_train_loss:.4f}, Train Acc: {train_acc:.3f} | '
                  f'Test Loss: {avg_test_loss:.4f}, Test Acc: {test_acc:.3f}')
            
            # 保存最佳模型
            if test_acc > best_test_acc:
                best_test_acc = test_acc
                torch.save(self.encoder.state_dict(), save_path.replace('.pth', '_best.pth'))
                print(f'  → New best model saved! Test Acc: {test_acc:.3f}')
            
            # 每20个epoch保存一次检查点
            if (epoch + 1) % 20 == 0:
                checkpoint_path = save_path.replace('.pth', f'_epoch{epoch+1}.pth')
                torch.save(self.encoder.state_dict(), checkpoint_path)
                print(f'  → Checkpoint saved at epoch {epoch+1}')
        
        # 训练完成后保存最终模型
        torch.save(self.encoder.state_dict(), save_path)
        
        # 打印最佳结果
        print(f"\nPretraining completed!")
        print(f"Best test accuracy: {best_test_acc:.3f}")
        
        # 返回训练历史
        history = {
            'train_loss': train_losses,
            'train_acc': train_accs,
            'test_loss': test_losses,
            'test_acc': test_accs,
            'best_test_acc': best_test_acc
        }
        
        return history

    def load_pretrained_encoder(self, model_path):
        """加载预训练好的编码器"""
        self.encoder.load_state_dict(torch.load(model_path, map_location=self.device))
        print(f"Loaded pretrained encoder from {model_path}")


if __name__ == "__main__":

    data_directory = "D:\\JUST_condition1"  # 替换为您的CSV文件目录
    
    try:
        # 创建数据加载器（按标签比例划分）
        train_loader, test_loader, label_mapping = create_data_loaders(
            data_dir=data_directory,
            batch_size=32,
            train_ratio=0.8,         # 训练集比例
            downsample_ratio=5,      # 下采样比例5:1
            window_size=1024,        # 窗口大小
            overlap=0,             # 重叠大小
            noise_std=0.01,          # 噪声标准差
            add_noise=True,          # 是否添加噪声
            random_seed=42           # 随机种子
        )

    except Exception as e:
        print(f"Error: {str(e)}")

    pretrainer = Pretrainer(num_classes_pretrain=len(label_mapping))


    # 进行训练并获取历史记录
    history = pretrainer.train(
        train_loader=train_loader,
        test_loader=test_loader,
        epochs=20,
        save_path='pretrained_just_encoder.pth'
    )

    plot_training_history(history, save_path='training_just_history.png')
    
    # pretrainer.load_pretrained_encoder('pretrained_hust_encoder_best.pth')
    # # 进行训练并获取历史记录
    # history = pretrainer.train(
    #     train_loader=train_loader,
    #     test_loader=test_loader,
    #     epochs=20,
    #     save_path='pretrained_hust_just_encoder.pth'
    # )

    # plot_training_history(history, save_path='training_hust_just_history.png')