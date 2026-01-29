import re
import matplotlib.pyplot as plt
import pandas as pd

def analyze_training_log(log_file, output_image='training_curves.png'):
    """
    分析训练日志，绘制训练和验证loss曲线
    
    Args:
        log_file: 日志文件路径
        output_image: 输出图像文件名
    """
    
    # 存储epoch数据
    epochs_data = []
    
    with open(log_file, 'r', encoding='utf-8') as f:
        lines = f.readlines()
    
    current_epoch = None
    epoch_data = {}
    
    for line in lines:
        # 提取epoch开始信息
        epoch_match = re.search(r'Epoch (\d+) Start!', line)
        if epoch_match:
            if epoch_data and current_epoch is not None:
                # 确保有训练和验证loss数据才添加
                if 'train_loss' in epoch_data and 'valid_loss' in epoch_data:
                    epochs_data.append(epoch_data)
            
            current_epoch = int(epoch_match.group(1))
            epoch_data = {'epoch': current_epoch}
        
        # 提取训练loss
        if '(train)' in line and 'loss =' in line:
            train_loss_match = re.search(r'loss = (\d+\.\d+)', line)
            if train_loss_match:
                epoch_data['train_loss'] = float(train_loss_match.group(1))
        
        # 提取验证loss
        if '(valid)' in line and 'total_loss =' in line:
            valid_loss_match = re.search(r'total_loss = (\d+\.\d+)', line)
            if valid_loss_match:
                epoch_data['valid_loss'] = float(valid_loss_match.group(1))
    
    # 添加最后一个epoch的数据
    if epoch_data and current_epoch is not None:
        if 'train_loss' in epoch_data and 'valid_loss' in epoch_data:
            epochs_data.append(epoch_data)
    
    # 转换为DataFrame
    df = pd.DataFrame(epochs_data)
    
    if df.empty:
        print("未找到训练数据！")
        return
    
    print(f"成功解析 {len(df)} 个epoch的数据")
    print(f"Epoch范围: {df['epoch'].min()} - {df['epoch'].max()}")
    
    # 绘制loss曲线
    plt.figure(figsize=(12, 8))
    
    # 训练loss曲线
    plt.subplot(2, 1, 1)
    plt.plot(df['epoch'], df['train_loss'], 'b-', linewidth=2, label='Training Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Training Loss')
    plt.title('Training Loss Curve')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # 验证loss曲线
    plt.subplot(2, 1, 2)
    plt.plot(df['epoch'], df['valid_loss'], 'r-', linewidth=2, label='Validation Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Validation Loss')
    plt.title('Validation Loss Curve')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(output_image, dpi=300, bbox_inches='tight')
    print(f"训练曲线已保存为: {output_image}")
    
    # 显示统计信息
    print("\n=== 训练统计信息 ===")
    print(f"最终训练loss: {df['train_loss'].iloc[-1]:.4f}")
    print(f"最终验证loss: {df['valid_loss'].iloc[-1]:.4f}")
    print(f"最小训练loss: {df['train_loss'].min():.4f} (Epoch {df.loc[df['train_loss'].idxmin(), 'epoch']})")
    print(f"最小验证loss: {df['valid_loss'].min():.4f} (Epoch {df.loc[df['valid_loss'].idxmin(), 'epoch']})")
    
    return df

def plot_combined_loss(log_file, output_image='combined_loss_curve.png'):
    """
    绘制训练和验证loss在同一张图上的对比曲线
    """
    
    df = analyze_training_log(log_file, output_image=None)
    
    if df is None:
        return
    
    plt.figure(figsize=(12, 6))
    
    # 绘制双y轴图表
    fig, ax1 = plt.subplots(figsize=(12, 6))
    
    # 训练loss（左轴）
    color = 'tab:blue'
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Training Loss', color=color)
    line1 = ax1.plot(df['epoch'], df['train_loss'], color=color, linewidth=2, label='Training Loss')
    ax1.tick_params(axis='y', labelcolor=color)
    ax1.grid(True, alpha=0.3)
    
    # 验证loss（右轴）
    ax2 = ax1.twinx()
    color = 'tab:red'
    ax2.set_ylabel('Validation Loss', color=color)
    line2 = ax2.plot(df['epoch'], df['valid_loss'], color=color, linewidth=2, label='Validation Loss')
    ax2.tick_params(axis='y', labelcolor=color)
    
    # 合并图例
    lines = line1 + line2
    labels = [l.get_label() for l in lines]
    ax1.legend(lines, labels, loc='upper right')
    
    plt.title('Training and Validation Loss Curves')
    plt.tight_layout()
    plt.savefig(output_image, dpi=300, bbox_inches='tight')
    print(f"组合loss曲线已保存为: {output_image}")

# 使用示例
if __name__ == "__main__":
    log_file = "/data/Lushanhr/popularity/MMRA/baselines/CBAN_with_insight/improvegatedmodel.log"  # 你的日志文件路径
    
    # 分析训练日志并生成图像
    try:
        # 生成分开的loss曲线
        df = analyze_training_log(log_file, "training_validation_loss.png")
        
        # 生成组合的loss曲线
        plot_combined_loss(log_file, "combined_loss_curves.png")
        
        print("\n分析完成！")
        
    except FileNotFoundError:
        print(f"错误：找不到文件 {log_file}")
    except Exception as e:
        print(f"分析过程中出现错误: {e}")