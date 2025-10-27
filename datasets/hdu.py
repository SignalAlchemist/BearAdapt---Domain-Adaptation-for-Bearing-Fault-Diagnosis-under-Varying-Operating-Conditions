import os
import scipy.io
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from collections import defaultdict
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
import warnings
warnings.filterwarnings('ignore')

class VibrationDataProcessor:
    def __init__(self, base_path, fault_classes, condition, downsample_ratio=1, 
                 window_size=1024, overlap=512, noise_std=0.01, use_column=1):
        """
        振动信号处理器（适用于源域和目标域）
        Args:
            base_path: 基础路径
            fault_classes: 故障类别列表
            condition: 工况条件
            downsample_ratio: 下采样比例 (默认1，即不下采样)
            window_size: 窗口大小
            overlap: 窗口重叠大小
            noise_std: 高斯噪声标准差
            use_column: 使用的数据列索引（默认第2列，索引为1）
        """
        self.base_path = base_path
        self.fault_classes = fault_classes
        self.condition = condition
        self.downsample_ratio = downsample_ratio
        self.window_size = window_size
        self.overlap = overlap
        self.noise_std = noise_std
        self.use_column = use_column
        
        # 创建标签映射
        self.label_mapping = {fault: idx for idx, fault in enumerate(fault_classes)}
        print(f"Label mapping: {self.label_mapping}")
    
    def extract_label_from_folder(self, folder_path):
        """从文件夹路径中提取标签"""
        folder_name = os.path.basename(folder_path)
        for fault_class in self.fault_classes:
            if fault_class in folder_name:
                return fault_class
        return None
    
    def downsample_signal(self, signal):
        """下采样（按指定比例）"""
        if self.downsample_ratio == 1:
            return signal  # 不下采样
        signal_downsampled = signal[::self.downsample_ratio]
        return signal_downsampled
    
    def sliding_window_segmentation(self, signal):
        """滑动窗口分割"""
        if len(signal) < self.window_size:
            return np.array([])
            
        step_size = self.window_size - self.overlap
        n_windows = (len(signal) - self.window_size) // step_size + 1
        
        windows = []
        for i in range(n_windows):
            start_idx = i * step_size
            end_idx = start_idx + self.window_size
            window = signal[start_idx:end_idx]
            windows.append(window)
        
        return np.array(windows)
    
    def z_score_normalize(self, windows):
        """均值方差归一化（Z-score标准化）"""
        normalized_windows = []
        for window in windows:
            mean = np.mean(window)
            std = np.std(window)
            if std < 1e-8:
                std = 1e-8
            normalized = (window - mean) / std
            normalized_windows.append(normalized)
        return np.array(normalized_windows)
    
    def add_gaussian_noise(self, windows):
        """添加高斯噪声"""
        if self.noise_std <= 0:
            return windows
        noise = np.random.normal(0, self.noise_std, windows.shape)
        return windows + noise
    
    def process_single_file(self, file_path, fault_class, add_noise=True):
        """处理单个mat文件"""
        try:
            # 加载mat文件
            mat_data = scipy.io.loadmat(file_path)
            vibration_data = mat_data['Data']  # 变量名为'Data'
            
            # 提取第2列数据（索引为1）
            if vibration_data.shape[1] > self.use_column:
                signal = vibration_data[:, self.use_column]
            else:
                print(f"Warning: File {file_path} doesn't have column {self.use_column + 1}")
                return None, None
            
            label = self.label_mapping.get(fault_class, -1)
            if label == -1:
                print(f"Warning: Unknown fault class '{fault_class}'")
                return None, None
            
            filename = os.path.basename(file_path)
            print(f"Processing: {filename} -> Fault: {fault_class}({label}), Signal length: {len(signal)}")
            
            # 处理流程
            # 1. 下采样
            signal_downsampled = self.downsample_signal(signal)
            print(f"  After downsampling (ratio {self.downsample_ratio}): {len(signal_downsampled)} points")
            
            # 2. 滑动窗口分割
            windows = self.sliding_window_segmentation(signal_downsampled)
            
            if len(windows) == 0:
                print(f"Warning: No windows created for {filename}")
                return None, None
            
            print(f"  Created {len(windows)} windows")
            
            # 3. 归一化
            windows_normalized = self.z_score_normalize(windows)
            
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
    
    def create_dataset(self, use_all_files=True, specific_file_index=0, add_noise=True):
        """创建数据集
        Args:
            use_all_files: 是否使用所有文件（True用于源域，False用于目标域）
            specific_file_index: 当use_all_files=False时，指定使用哪个文件
            add_noise: 是否添加噪声
        """
        all_features = []
        all_labels = []
        file_stats = defaultdict(int)
        
        print(f"Creating dataset for condition: {self.condition}")
        print(f"Base path: {self.base_path}")
        print(f"Use all files: {use_all_files}")
        
        for fault_class in self.fault_classes:
            # 构建文件夹路径
            condition_folder = os.path.join(self.base_path, fault_class, self.condition)
            
            if not os.path.exists(condition_folder):
                print(f"Warning: Folder {condition_folder} does not exist")
                continue
            
            # 获取mat文件
            mat_files = [f for f in os.listdir(condition_folder) if f.endswith('.mat')]
            
            if not mat_files:
                print(f"Warning: No .mat files found in {condition_folder}")
                continue
            
            print(f"\nProcessing fault class: {fault_class}")
            print(f"Found {len(mat_files)} .mat files in {condition_folder}")
            
            # 选择要处理的文件
            if use_all_files:
                files_to_process = mat_files
            else:
                if specific_file_index < len(mat_files):
                    files_to_process = [mat_files[specific_file_index]]
                else:
                    files_to_process = [mat_files[0]]
                print(f"Using specific file: {files_to_process[0]}")
            
            for filename in files_to_process:
                file_path = os.path.join(condition_folder, filename)
                
                features, labels = self.process_single_file(file_path, fault_class, add_noise)
                
                if features is not None and labels is not None:
                    all_features.append(features)
                    all_labels.append(labels)
                    file_stats[fault_class] += len(features)
        
        if not all_features:
            raise ValueError("No valid data found!")
        
        # 合并所有数据
        X = np.vstack(all_features)
        y = np.hstack(all_labels)
        
        # 打印统计信息
        print("\n" + "="*50)
        print("Dataset Statistics")
        print("="*50)
        print(f"Condition: {self.condition}")
        print(f"Use all files: {use_all_files}")
        print(f"Downsample ratio: {self.downsample_ratio}")
        print(f"Window size: {self.window_size}")
        print(f"Overlap: {self.overlap}")
        print(f"Total samples: {len(X)}")
        print(f"Feature shape: {X.shape}")
        print("\nSamples per class:")
        for fault_class, label_idx in self.label_mapping.items():
            count = np.sum(y == label_idx)
            print(f"  {fault_class} (class {label_idx}): {count} samples")
        
        return X, y

class VibrationDataset(Dataset):
    """PyTorch数据集类"""
    def __init__(self, features, labels):
        # 调整维度为 (batch_size, 1, sequence_length) 适合1D CNN
        self.features = torch.FloatTensor(features).unsqueeze(1)
        self.labels = torch.LongTensor(labels)
    
    def __len__(self):
        return len(self.features)
    
    def __getitem__(self, idx):
        return self.features[idx], self.labels[idx]

def create_domain_datasets(base_path, fault_classes, source_condition, target_condition, 
                          batch_size=32, train_ratio=0.8, target_train_ratio=0.7,
                          downsample_ratio=1, window_size=1024, overlap=512, 
                          noise_std=0.01, target_file_index=0, random_seed=42):
    """
    创建源域和目标域数据集（目标域也划分训练测试集）
    Args:
        base_path: 基础路径
        fault_classes: 故障类别列表
        source_condition: 源域工况
        target_condition: 目标域工况
        batch_size: 批次大小
        train_ratio: 源域训练集比例
        target_train_ratio: 目标域训练集比例（用于域适应）
        downsample_ratio: 下采样比例
        window_size: 窗口大小
        overlap: 窗口重叠大小
        noise_std: 高斯噪声标准差
        target_file_index: 目标域使用的文件索引
        random_seed: 随机种子
    Returns:
        source_train_loader: 源域训练集数据加载器
        source_test_loader: 源域测试集数据加载器
        target_train_loader: 目标域训练集数据加载器（用于域适应）
        target_test_loader: 目标域测试集数据加载器（用于验证）
        label_mapping: 标签映射字典
    """
    # 设置随机种子
    np.random.seed(random_seed)
    torch.manual_seed(random_seed)
    
    print("=" * 60)
    print("CREATING SOURCE DOMAIN DATASET")
    print("=" * 60)
    
    # 创建源域处理器（使用所有文件）
    source_processor = VibrationDataProcessor(
        base_path=base_path,
        fault_classes=fault_classes,
        condition=source_condition,
        downsample_ratio=downsample_ratio,
        window_size=window_size,
        overlap=overlap,
        noise_std=noise_std
    )
    
    # 创建源域数据集（使用所有文件）
    X_source, y_source = source_processor.create_dataset(
        use_all_files=True,
        add_noise=True
    )
    
    # 划分源域训练集和测试集
    X_source_train, X_source_test, y_source_train, y_source_test = train_test_split(
        X_source, y_source, 
        train_size=train_ratio, 
        # test_size=1-train_ratio,
        stratify=y_source,
        random_state=random_seed,
        shuffle=True
    )
    
    # 创建源域数据集对象
    source_train_dataset = VibrationDataset(X_source_train, y_source_train)
    source_test_dataset = VibrationDataset(X_source_test, y_source_test)
    
    print("\n" + "=" * 60)
    print("CREATING TARGET DOMAIN DATASET")
    print("=" * 60)
    
    # 创建目标域处理器（只使用1个文件）
    target_processor = VibrationDataProcessor(
        base_path=base_path,
        fault_classes=fault_classes,
        condition=target_condition,
        downsample_ratio=downsample_ratio,
        window_size=window_size,
        overlap=overlap,
        noise_std=noise_std
    )
    
    # 创建目标域数据集（只使用1个文件）
    X_target, y_target = target_processor.create_dataset(
        use_all_files=False,
        specific_file_index=target_file_index,
        add_noise=True
    )
    
    # 目标域也划分训练集和测试集
    X_target_train, X_target_test, y_target_train, y_target_test = train_test_split(
        X_target, y_target, 
        train_size=target_train_ratio, 
        # test_size=1-target_train_ratio,
        stratify=y_target,
        random_state=random_seed,
        shuffle=True
    )
    
    # 创建目标域数据集对象
    target_train_dataset = VibrationDataset(X_target_train, y_target_train)
    target_test_dataset = VibrationDataset(X_target_test, y_target_test)
    
    # 创建数据加载器
    source_train_loader = DataLoader(source_train_dataset, batch_size=batch_size, shuffle=True)
    source_test_loader = DataLoader(source_test_dataset, batch_size=batch_size, shuffle=False)
    target_train_loader = DataLoader(target_train_dataset, batch_size=batch_size, shuffle=True)
    target_test_loader = DataLoader(target_test_dataset, batch_size=batch_size, shuffle=False)
    
    # 打印详细统计信息
    print("\n" + "=" * 60)
    print("DATASET SUMMARY")
    print("=" * 60)
    
    print(f"\nSource Domain ({source_condition}):")
    print(f"  Training set: {len(source_train_dataset)} samples ({train_ratio*100:.1f}%)")
    print(f"  Test set: {len(source_test_dataset)} samples ({(1-train_ratio)*100:.1f}%)")
    print(f"  Total: {len(source_train_dataset) + len(source_test_dataset)} samples")
    
    print(f"\nTarget Domain ({target_condition}):")
    print(f"  Training set (域适应): {len(target_train_dataset)} samples ({target_train_ratio*100:.1f}%)")
    print(f"  Test set (验证): {len(target_test_dataset)} samples ({(1-target_train_ratio)*100:.1f}%)")
    print(f"  Total: {len(target_train_dataset) + len(target_test_dataset)} samples")
    print(f"  Using file index: {target_file_index}")
    
    print("\nClass distribution in Source Training set:")
    for fault_class, label_idx in source_processor.label_mapping.items():
        count = np.sum(y_source_train == label_idx)
        percentage = count / len(y_source_train) * 100
        print(f"  {fault_class} (class {label_idx}): {count} samples ({percentage:.1f}%)")
    
    print("\nClass distribution in Source Test set:")
    for fault_class, label_idx in source_processor.label_mapping.items():
        count = np.sum(y_source_test == label_idx)
        percentage = count / len(y_source_test) * 100
        print(f"  {fault_class} (class {label_idx}): {count} samples ({percentage:.1f}%)")
    
    print("\nClass distribution in Target Training set (域适应):")
    for fault_class, label_idx in target_processor.label_mapping.items():
        count = np.sum(y_target_train == label_idx)
        percentage = count / len(y_target_train) * 100 if len(y_target_train) > 0 else 0
        print(f"  {fault_class} (class {label_idx}): {count} samples ({percentage:.1f}%)")
    
    print("\nClass distribution in Target Test set (验证):")
    for fault_class, label_idx in target_processor.label_mapping.items():
        count = np.sum(y_target_test == label_idx)
        percentage = count / len(y_target_test) * 100 if len(y_target_test) > 0 else 0
        print(f"  {fault_class} (class {label_idx}): {count} samples ({percentage:.1f}%)")
    
    return (source_train_loader, source_test_loader, 
            target_train_loader, target_test_loader, 
            source_processor.label_mapping)

# 使用示例
def main():
    # 配置参数
    base_path = "D:\\HDU BEARING DATASET"
    fault_classes = [
        "1 Normal", "2 IF", "3 OF", "4 BF", "5 CF",
        "6 IF&OF", "7 IF&BF", "8 IF&CF", "9 OF&BF", "A IF&OF&BF"
    ]
    source_condition = "rpm400_f600"
    target_condition = "rpm600_f600"
    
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
        
        # 测试数据加载器
        print("\n" + "=" * 60)
        print("TESTING DATA LOADERS")
        print("=" * 60)
        
        print("\nSource Training Loader (first 2 batches):")
        for batch_idx, (data, labels) in enumerate(source_train_loader):
            print(f"  Batch {batch_idx + 1}:")
            print(f"    Data shape: {data.shape}")  # [batch_size, 1, 1024]
            print(f"    Labels shape: {labels.shape}")
            print(f"    Label distribution: {torch.bincount(labels).tolist()}")
            if batch_idx == 1:
                break
        
        print("\nSource Test Loader (first batch):")
        for batch_idx, (data, labels) in enumerate(source_test_loader):
            print(f"  Batch {batch_idx + 1}:")
            print(f"    Data shape: {data.shape}")
            print(f"    Labels shape: {labels.shape}")
            print(f"    Label distribution: {torch.bincount(labels).tolist()}")
            break
        
        print("\nTarget Training Loader (域适应, first batch):")
        for batch_idx, (data, labels) in enumerate(target_train_loader):
            print(f"  Batch {batch_idx + 1}:")
            print(f"    Data shape: {data.shape}")
            print(f"    Labels shape: {labels.shape}")
            print(f"    Label distribution: {torch.bincount(labels).tolist()}")
            break
        
        print("\nTarget Test Loader (验证, first batch):")
        for batch_idx, (data, labels) in enumerate(target_test_loader):
            print(f"  Batch {batch_idx + 1}:")
            print(f"    Data shape: {data.shape}")
            print(f"    Labels shape: {labels.shape}")
            print(f"    Label distribution: {torch.bincount(labels).tolist()}")
            break
        
        print(f"\nLabel mapping: {label_mapping}")
        
        # 打印各数据集大小汇总
        print("\n" + "=" * 60)
        print("FINAL DATASET SIZES")
        print("=" * 60)
        print(f"源域训练集: {len(source_train_loader.dataset)} 样本")
        print(f"源域测试集: {len(source_test_loader.dataset)} 样本")
        print(f"目标域训练集 (域适应): {len(target_train_loader.dataset)} 样本")
        print(f"目标域测试集 (验证): {len(target_test_loader.dataset)} 样本")
        
    except Exception as e:
        print(f"Error: {str(e)}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()