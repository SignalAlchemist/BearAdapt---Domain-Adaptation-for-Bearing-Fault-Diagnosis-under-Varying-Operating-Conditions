import os
import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from collections import defaultdict
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
import warnings
warnings.filterwarnings('ignore')

class VibrationDataProcessor:
    def __init__(self, downsample_ratio=5, window_size=1024, overlap=512, noise_std=0.01):
        """
        振动信号处理器
        Args:
            downsample_ratio: 下采样比例 (默认5:1)
            window_size: 窗口大小
            overlap: 窗口重叠大小
            noise_std: 高斯噪声标准差
        """
        self.downsample_ratio = downsample_ratio
        self.window_size = window_size
        self.overlap = overlap
        self.noise_std = noise_std
        
        # 标签映射 - 根据您的文件名格式调整
        self.label_mapping = {
            'N': 0,   # 正常
            'I': 1,   # 内圈故障
            'O': 2,   
            'B1': 3    # 滚珠故障
        }
    
    def extract_label_from_filename(self, filename):
        """从文件名中提取标签"""
        # 去掉扩展名
        name_without_ext = os.path.splitext(filename)[0]
        
        # 按照" - "分割文件名
        parts = name_without_ext.split('-')
        if len(parts) >= 2:
            label_str = parts[1].strip()  # 第二个部分是故障类型
            return label_str
        else:
            return None
    
    def extract_vibration_columns(self, df):
        """提取振动信号列"""
        # 第一、四、五、六列为垂直振动信号    1, 其他通道看不出来区别，自己训练自己测试差别很大
        vertical_columns = [1]
        # 第二、三列为水平振动信号 (索引0为时间戳)  2, 3
        horizontal_columns = [3]
        
        vertical_signals = df.iloc[:, vertical_columns].values
        horizontal_signals = df.iloc[:, horizontal_columns].values
        
        return vertical_signals, horizontal_signals
    
    def downsample_signal(self, signal):
        """下采样（按指定比例）"""
        if len(signal.shape) == 1:
            signal_downsampled = signal[::self.downsample_ratio]
        else:
            signal_downsampled = signal[::self.downsample_ratio, :]
        return signal_downsampled
    
    def sliding_window_segmentation(self, signal):
        """滑动窗口分割"""
        if len(signal.shape) == 1:
            signal = signal.reshape(-1, 1)
        
        n_samples, n_channels = signal.shape
        step_size = self.window_size - self.overlap
        
        if n_samples < self.window_size:
            return np.array([])
        
        n_windows = (n_samples - self.window_size) // step_size + 1
        
        windows = []
        for i in range(n_windows):
            start_idx = i * step_size
            end_idx = start_idx + self.window_size
            window = signal[start_idx:end_idx, :]
            windows.append(window)
        
        return np.array(windows)
    
    def z_score_normalize(self, windows):
        """均值方差归一化（Z-score标准化）"""
        normalized_windows = []
        for window in windows:
            # 对每个通道分别归一化
            normalized_window = []
            for channel in range(window.shape[1]):
                channel_data = window[:, channel]
                mean = np.mean(channel_data)
                std = np.std(channel_data)
                if std < 1e-8:
                    std = 1e-8
                normalized_channel = (channel_data - mean) / std
                normalized_window.append(normalized_channel)
            
            normalized_window = np.column_stack(normalized_window)
            normalized_windows.append(normalized_window)
        
        return np.array(normalized_windows)
    
    def add_gaussian_noise(self, windows):
        """添加高斯噪声"""
        if self.noise_std <= 0:
            return windows
        noise = np.random.normal(0, self.noise_std, windows.shape)
        return windows + noise
    
    def process_single_file(self, file_path, add_noise=True):
        """处理单个CSV文件"""
        try:
            # 加载CSV文件
            df = pd.read_csv(file_path)
            
            # 提取标签
            filename = os.path.basename(file_path)
            label_str = self.extract_label_from_filename(filename)
            
            if label_str is None:
                print(f"Warning: Cannot extract label from filename: {filename}")
                return None, None
            
            label = self.label_mapping.get(label_str, -1)
            
            if label == -1:
                print(f"Warning: Unknown label '{label_str}' in file {filename}")
                return None, None
            
            print(f"Processing: {filename} -> Label: {label_str}({label}), Data shape: {df.shape}")
            
            # 提取振动信号
            vertical_signals, horizontal_signals = self.extract_vibration_columns(df)
            print(f"  Vertical signals shape: {vertical_signals.shape}")
            print(f"  Horizontal signals shape: {horizontal_signals.shape}")
            
            all_windows = []
            
            # 处理垂直振动信号
            for col_idx in range(vertical_signals.shape[1]):
                signal = vertical_signals[:, col_idx]
                
                # 处理流程
                # 1. 下采样
                signal_downsampled = self.downsample_signal(signal)
                
                # 2. 滑动窗口分割
                windows = self.sliding_window_segmentation(signal_downsampled)
                
                if len(windows) > 0:
                    all_windows.extend(windows)
            
            # 处理水平振动信号
            for col_idx in range(horizontal_signals.shape[1]):
                signal = horizontal_signals[:, col_idx]
                
                # 处理流程
                # 1. 下采样
                signal_downsampled = self.downsample_signal(signal)
                
                # 2. 滑动窗口分割
                windows = self.sliding_window_segmentation(signal_downsampled)
                
                if len(windows) > 0:
                    all_windows.extend(windows)
            
            if len(all_windows) == 0:
                print(f"Warning: No windows created for {filename}")
                return None, None
            
            all_windows = np.array(all_windows)
            print(f"  Total windows created: {len(all_windows)}")
            
            # 3. 归一化
            windows_normalized = self.z_score_normalize(all_windows)
            
            # 4. 添加高斯噪声（可选）
            if add_noise:
                windows_final = self.add_gaussian_noise(windows_normalized)
                print(f"  Added Gaussian noise (std={self.noise_std})")
            else:
                windows_final = windows_normalized
            
            # 创建对应的标签数组
            labels = np.full(len(windows_final), label)
            
            return windows_final, labels
            
        except Exception as e:
            print(f"Error processing file {file_path}: {str(e)}")
            return None, None
    
    def create_dataset(self, data_dir, add_noise=True):
        """创建完整的数据集"""
        all_features = []
        all_labels = []
        file_stats = defaultdict(int)
        
        # 遍历目录下的所有CSV文件
        csv_files = [f for f in os.listdir(data_dir) if f.endswith('.csv')]

        # # 筛选第一次采集的文件
        # first_samples = []
        # for file in csv_files:
        #     if file.split('-')[-1] == '1.csv':
        #         first_samples.append(file)
        
        if not csv_files:
            raise ValueError(f"No .csv files found in directory: {data_dir}")
        
        print(f"Found {len(csv_files)} .csv files")

        for filename in csv_files:
            file_path = os.path.join(data_dir, filename)
            
            features, labels = self.process_single_file(file_path, add_noise)
            
            if features is not None and labels is not None:
                all_features.append(features)
                all_labels.append(labels)
                
                label_str = self.extract_label_from_filename(filename)
                file_stats[label_str] += len(features)
        
        if not all_features:
            raise ValueError("No valid data found in the directory!")
        
        # 合并所有数据
        X = np.vstack(all_features)
        y = np.hstack(all_labels)
        
        # 打印统计信息
        print("\n" + "="*50)
        print("Dataset Statistics")
        print("="*50)
        print(f"Downsample ratio: {self.downsample_ratio}")
        print(f"Window size: {self.window_size}")
        print(f"Overlap: {self.overlap}")
        print(f"Total samples: {len(X)}")
        print(f"Feature shape: {X.shape}")
        print("\nSamples per class:")
        for label_str, label_idx in self.label_mapping.items():
            count = np.sum(y == label_idx)
            print(f"  {label_str} (class {label_idx}): {count} samples")
        
        print("\nFiles processed per label:")
        for label_str, count in file_stats.items():
            print(f"  {label_str}: {count} samples")
        
        return X, y

class VibrationDataset(Dataset):
    """PyTorch数据集类"""
    def __init__(self, features, labels):
        # 将特征转换为适合CNN输入的格式 (batch_size, channels, sequence_length)
        if len(features.shape) == 3:
            # 如果特征是多通道的，调整维度顺序
            self.features = torch.FloatTensor(features).transpose(1, 2)
        else:
            # 如果是单通道，添加通道维度
            self.features = torch.FloatTensor(features).unsqueeze(1)
        
        self.labels = torch.LongTensor(labels)
    
    def __len__(self):
        return len(self.features)
    
    def __getitem__(self, idx):
        return self.features[idx], self.labels[idx]

def create_data_loaders(data_dir, batch_size=32, train_ratio=0.8, 
                       downsample_ratio=5, window_size=1024, overlap=512, 
                       noise_std=0.01, add_noise=True, random_seed=42):
    """
    创建数据加载器（按标签比例划分训练集和测试集）
    Args:
        data_dir: 数据目录路径
        batch_size: 批次大小
        train_ratio: 训练集比例
        downsample_ratio: 下采样比例
        window_size: 窗口大小
        overlap: 窗口重叠大小
        noise_std: 高斯噪声标准差
        add_noise: 是否添加噪声
        random_seed: 随机种子
    Returns:
        train_loader: 训练集数据加载器
        test_loader: 测试集数据加载器
        label_mapping: 标签映射字典
    """
    # 设置随机种子
    np.random.seed(random_seed)
    torch.manual_seed(random_seed)
    
    # 创建处理器
    processor = VibrationDataProcessor(
        downsample_ratio=downsample_ratio,
        window_size=window_size,
        overlap=overlap,
        noise_std=noise_std
    )
    
    # 创建数据集
    print("Creating dataset...")
    X, y = processor.create_dataset(data_dir, add_noise=add_noise)
    
    # 按标签比例划分数据集
    print("\n" + "="*50)
    print("Stratified Data Splitting")
    print("="*50)
    
    # 使用sklearn的train_test_split进行分层抽样
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, 
        train_size=train_ratio, 
        test_size=1-train_ratio,
        stratify=y,  # 按标签分层抽样
        random_state=random_seed,
        shuffle=True
    )
    
    # 创建数据集对象
    train_dataset = VibrationDataset(X_train, y_train)
    test_dataset = VibrationDataset(X_test, y_test)
    
    # 创建数据加载器
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    
    # 打印详细的划分统计信息
    print(f"\nData Split (Stratified):")
    print(f"  Training set: {len(train_dataset)} samples ({train_ratio*100:.1f}%)")
    print(f"  Test set: {len(test_dataset)} samples ({(1-train_ratio)*100:.1f}%)")
    
    print("\nClass distribution in Training set:")
    train_labels = y_train
    for label_str, label_idx in processor.label_mapping.items():
        count = np.sum(train_labels == label_idx)
        percentage = count / len(train_labels) * 100
        print(f"  {label_str} (class {label_idx}): {count} samples ({percentage:.1f}%)")
    
    print("\nClass distribution in Test set:")
    test_labels = y_test
    for label_str, label_idx in processor.label_mapping.items():
        count = np.sum(test_labels == label_idx)
        percentage = count / len(test_labels) * 100
        print(f"  {label_str} (class {label_idx}): {count} samples ({percentage:.1f}%)")
    
    # 验证分层抽样的效果
    print("\nOriginal class distribution:")
    original_labels = y
    for label_str, label_idx in processor.label_mapping.items():
        count = np.sum(original_labels == label_idx)
        percentage = count / len(original_labels) * 100
        print(f"  {label_str} (class {label_idx}): {count} samples ({percentage:.1f}%)")
    
    return train_loader, test_loader, processor.label_mapping

# 使用示例
def main():
    # 数据目录路径 - 请替换为实际路径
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
        
        # 测试数据加载器
        print("\n" + "="*50)
        print("Testing Data Loaders")
        print("="*50)
        
        # 测试训练集
        print("Training Loader:")
        for batch_idx, (data, labels) in enumerate(train_loader):
            print(f"  Batch {batch_idx + 1}:")
            print(f"    Data shape: {data.shape}")  # 应该是 [batch_size, channels, sequence_length]
            print(f"    Labels shape: {labels.shape}")
            print(f"    Label distribution: {torch.bincount(labels).tolist()}")
            
            if batch_idx == 2:  # 只显示前3个batch
                break
        
        # 测试测试集
        print("\nTest Loader:")
        for batch_idx, (data, labels) in enumerate(test_loader):
            print(f"  Batch {batch_idx + 1}:")
            print(f"    Data shape: {data.shape}")
            print(f"    Labels shape: {labels.shape}")
            print(f"    Label distribution: {torch.bincount(labels).tolist()}")
            
            if batch_idx == 1:  # 只显示前2个batch
                break
        
        print(f"\nLabel mapping: {label_mapping}")
        
    except Exception as e:
        print(f"Error: {str(e)}")

# 如果只想创建数据集而不需要数据加载器
def create_simple_dataset(data_dir, save_path=None, **kwargs):
    """创建简单的数据集（numpy格式）"""
    processor = VibrationDataProcessor(**kwargs)
    
    print("Creating dataset...")
    X, y = processor.create_dataset(data_dir, add_noise=True)
    
    if save_path:
        # 保存数据集
        np.save(f"{save_path}_X.npy", X)
        np.save(f"{save_path}_y.npy", y)
        print(f"Dataset saved to {save_path}_X.npy and {save_path}_y.npy")
    
    return X, y, processor.label_mapping

if __name__ == "__main__":
    # 使用方法1: 创建完整的数据加载器（按标签比例划分）
    main()
    
    # 使用方法2: 创建简单的numpy数据集
    # data_dir = "path/to/your/csv/files"
    # X, y, label_mapping = create_simple_dataset(
    #     data_dir, 
    #     save_path="vibration_dataset",
    #     downsample_ratio=5,
    #     window_size=1024,
    #     overlap=512,
    #     noise_std=0.01
    # )