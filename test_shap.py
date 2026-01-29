import argparse
import os
from datetime import datetime
import logging
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
from sklearn.metrics import mean_absolute_error, mean_squared_error
from dataset import MyData, custom_collate_fn
from model import CBAN
from model_demand_designed_by_doubao import DemandEnhancedPopPred_V0, DemandEnhancedPopPred_MultiContrast, DemandEnhancedPopPred_ScoreGate

import random
import numpy as np
from scipy.stats import spearmanr
import json
import shap


BLUE = '\033[94m'
ENDC = '\033[0m'

Total_mean = []

def seed_init(seed):
    seed = int(seed)
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


# === 固定维度 ===
V_DIM = 2048
T_DIM = 384
U_DIM = 13
LLM_DIM = 384
TOTAL_DIM = V_DIM + T_DIM + U_DIM + 3 * LLM_DIM  # 3592







def print_init_msg(logger, args):
    logger.info(BLUE + 'Random Seed: ' + ENDC + f"{args.seed} ")

    logger.info(BLUE + 'Device: ' + ENDC + f"{args.device} ")

    logger.info(BLUE + 'Model: ' + ENDC + f"{args.model_path} ")

    logger.info(BLUE + "Dataset: " + ENDC + f"{args.dataset_id}")

    logger.info(BLUE + "Metric: " + ENDC + f"{args.metric}")

    logger.info(BLUE + "Testing Starts!" + ENDC)


def check_feature_sensitivity(model, X_test):
    model.eval()
    device = next(model.parameters()).device
    
    # 1. 原始预测
    x_tensor = torch.tensor(X_test, dtype=torch.float32).to(device)
    with torch.no_grad():
        start = 0
        v = x_tensor[:, start:start+V_DIM]; start += V_DIM
        t = x_tensor[:, start:start+T_DIM]; start += T_DIM
        u = x_tensor[:, start:start+U_DIM]; start += U_DIM
        p = x_tensor[:, start:start+LLM_DIM]; start += LLM_DIM
        i = x_tensor[:, start:start+LLM_DIM]; start += LLM_DIM
        w = x_tensor[:, start:start+LLM_DIM]
        
        orig_pred = model(v, t, None, u, p, i, w).cpu().numpy()

    # 2. 扰动预测：将 LLM 相关特征全部置零，观察预测值差异
    with torch.no_grad():
        # 创造一个“屏蔽 LLM 见解”的输入
        p_zero = torch.zeros_like(p)
        i_zero = torch.zeros_like(i)
        w_zero = torch.zeros_like(w)
        
        masked_pred = model(v, t, None, u, p_zero, i_zero, w_zero).cpu().numpy()

    diff = np.abs(orig_pred - masked_pred)
    print("\n" + "="*30)
    print("模型敏感度检查 (Model Sensitivity Check):")
    print(f"原始预测均值: {orig_pred.mean():.4f}")
    print(f"屏蔽LLM后预测均值: {masked_pred.mean():.4f}")
    print(f"平均绝对变化量: {diff.mean():.6f}")
    print(f"最大变化量: {diff.max():.6f}")
    print("="*30 + "\n")

def test(args):
    device = torch.device(args.device)

    model_id = args.model_id

    dataset_id = args.dataset_id

    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")

    folder_name = f"test_{model_id}_{dataset_id}_{timestamp}"

    father_folder_name = args.save

    if not os.path.exists(father_folder_name):
        os.makedirs(father_folder_name)

    folder_path = os.path.join(father_folder_name, folder_name)

    os.mkdir(folder_path)

    logger = logging.getLogger()

    logger.setLevel(logging.INFO)

    console_handler = logging.StreamHandler()

    console_handler.setLevel(logging.INFO)

    file_handler = logging.FileHandler(f'{father_folder_name}/{folder_name}/log.txt')

    file_handler.setLevel(logging.INFO)

    formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')

    console_handler.setFormatter(formatter)

    file_handler.setFormatter(formatter)

    logger.addHandler(console_handler)

    logger.addHandler(file_handler)

    batch_size = args.batch_size

    # test_data = MyData(os.path.join(os.path.join(args.dataset_path, args.dataset_id, 'verison4train.pkl')))
    test_data = MyData("data/SMPD_test_RAGtrans_tmp.pkl")

    test_data_loader = DataLoader(dataset=test_data, batch_size=len(test_data), collate_fn=custom_collate_fn)

    model = torch.load(args.model_path, weights_only=False)

    # print(model)

    def shap_model_wrapper(x):
        """
        x: np.ndarray of shape (N, 3592)
        Returns: np.ndarray of shape (N,) — predicted popularity score
        """
        device = next(model.parameters()).device
        x = torch.tensor(x, dtype=torch.float32).to(device)

        start = 0
        visual = x[:, start:start + V_DIM]; start += V_DIM
        textual = x[:, start:start + T_DIM]; start += T_DIM
        user_info = x[:, start:start + U_DIM]; start += U_DIM
        prac = x[:, start:start + LLM_DIM]; start += LLM_DIM
        intere = x[:, start:start + LLM_DIM]; start += LLM_DIM
        wonder = x[:, start:start + LLM_DIM]

        with torch.no_grad():
            model.eval()
            pred = model.forward(
                visual, textual, None, user_info,
                prac, intere, wonder
            )  # [N, 1]
        return pred.squeeze(-1).cpu().numpy()
    

    def collect_flat_data(data_loader, max_samples=500):
        flat_list = []
        count = 0
        for batch in data_loader:
            if count >= max_samples:
                break
            # 移到 CPU 避免内存溢出
            batch = [item.cpu() if isinstance(item, torch.Tensor) else item for item in batch]
            visual, textual, prac, intere, wonder, score, user_info, label = batch

            # === 调试：打印每个张量 shape ===
            print("Shapes:", 
                  visual.shape, textual.shape, user_info.shape,
                  prac.shape, intere.shape, wonder.shape)
            
            # 如果 visual 是 3D，比如 [B, N, D]，你需要池化（如 mean）
            if visual.dim() == 3:
                visual = visual.squeeze()
            if textual.dim() == 3:
                textual = textual.squeeze()
    
            # 确保所有都是 2D
            assert visual.dim() == 2, f"visual is {visual.dim()}D"
            assert textual.dim() == 2, f"textual is {textual.dim()}D"
            assert user_info.dim() == 2
            assert prac.dim() == 2
            assert intere.dim() == 2
            assert wonder.dim() == 2     


            combined = torch.cat([visual, textual, user_info, prac, intere, wonder], dim=1)  # [B, 3592]
            flat_list.append(combined)
            count += combined.size(0)
        
        X = torch.cat(flat_list, dim=0)[:max_samples].numpy()
        return X
    

    # 收集背景数据（用于SHAP期望值估计）
    print("Collecting background data...")
    X_background = collect_flat_data(test_data_loader, max_samples=100)

    # 收集少量测试样本用于解释（建议 <= 50，否则很慢）
    print("Collecting test samples for explanation...")
    X_test = collect_flat_data(test_data_loader, max_samples=150)

    check_feature_sensitivity(model, X_test)

    # ✅ 关键修改：显式使用 KernelExplainer
    print("Initializing SHAP KernelExplainer...")
# 1. 优化背景集：使用 K-means 聚类出 10 个代表性“背景点”，提高解释稳定性并加速
    print("Summarizing background data with K-means...")
    background_summary = shap.kmeans(X_background, 10) 

    # 2. 初始化解释器
    explainer = shap.KernelExplainer(
        model=shap_model_wrapper,
        data=background_summary,
        link="identity"
    )

    # 3. 计算 SHAP 值：关键在于增加 nsamples
    # 对于 3592 维，500-1000 是一个折中选择。如果你的机器跑得动，可以设为 2000
    print("Computing SHAP values (Increased samples for high-dim accuracy)...")
    shap_results = explainer.shap_values(X_test, nsamples=1000)

# 4. 定义索引区间（严格按照你的维度定义）
    v_idx = (0, V_DIM)                                      # 0 到 2048
    t_idx = (V_DIM, V_DIM + T_DIM)                          # 2048 到 2432
    u_idx = (V_DIM + T_DIM, V_DIM + T_DIM + U_DIM)          # 2432 到 2445 (13维)
    p_idx = (u_idx[1], u_idx[1] + LLM_DIM)                  # 2445 到 2829 (Practicality)
    i_idx = (p_idx[1], p_idx[1] + LLM_DIM)                  # 2829 到 3213 (Interactivity)
    w_idx = (i_idx[1], i_idx[1] + LLM_DIM)                  # 3213 到 3597 (Wonder)

    # 5. 打印对比表
    print("\n" + "="*75)
    # 增加表格宽度，显示所有三个 LLM 维度
    print(f"{'Sample':<8} | {'Prac':<10} | {'Intere':<10} | {'Wonder':<10} | {'Visual':<10}")
    print("-" * 75)

    for i in range(min(10, len(X_test))):
        # 分别对三个 LLM 维度进行求和聚合
        p_val = shap_results[i, p_idx[0]:p_idx[1]].sum()
        i_val = shap_results[i, i_idx[0]:i_idx[1]].sum()
        w_val = shap_results[i, w_idx[0]:w_idx[1]].sum()
        
        # 加上 Visual 作为参照，因为它是最主要的特征
        v_val = shap_results[i, v_idx[0]:v_idx[1]].sum()

        print(f"Sample {i+1:<2} | {p_val:>10.4f} | {i_val:>10.4f} | {w_val:>10.4f} | {v_val:>10.4f}")
    
    print("="*75)

    # 6. 最后的均值统计（三个都看）
    def get_mean_impact(start, end):
        return np.abs(shap_results[:, start:end].sum(axis=1)).mean()

    print(f"\n平均绝对贡献度 (Mean Absolute Impact):")
    print(f"- Practicality:  {get_mean_impact(*p_idx):.6f}")
    print(f"- Interactivity: {get_mean_impact(*i_idx):.6f}")
    print(f"- Wonder:        {get_mean_impact(*w_idx):.6f}")
    print(f"- Visual (Ref):  {get_mean_impact(*v_idx):.6f}")

def main():
    parser = argparse.ArgumentParser()

    parser.add_argument('--seed', default='2024', type=str, help='value of random seed')

    parser.add_argument('--device', default='cuda:3', type=str, help='device used in testing')

    parser.add_argument('--metric', default=['nRMSE', 'SRC', 'MAE'], type=list, help='the judgement of the testing')

    parser.add_argument('--save', default='test_results', type=str, help='folder to save the results')

    parser.add_argument('--batch_size', default=256, type=int, help='training batch size')

    parser.add_argument('--dataset_id', default='ICIP', type=str, help='id of dataset')

    parser.add_argument('--dataset_path', default=r'/data/Lushanhr/popularity/MMRA/data', type=str,
                        help='path of dataset folder')

    parser.add_argument('--model_id', default='CBAN', type=str, help='id of model')

    parser.add_argument('--model_path',
                        default=r"/data/Lushanhr/popularity/MMRA/baselines/CBAN_with_insight/train_results/train_InterpretableResidualFusion_ICIP_['nRMSE', 'SRC', 'MAE']_2026-01-25_10-21-54/trained_model/model_62.pth",
                        type=str, help='path of trained model')

    args = parser.parse_args()

    seed_init(args.seed)

    test(args)


if __name__ == "__main__":
    main()
