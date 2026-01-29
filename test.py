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
U_DIM = 8
LLM_DIM = 384
TOTAL_DIM = V_DIM + T_DIM + U_DIM + 3 * LLM_DIM  # 3592







def print_init_msg(logger, args):
    logger.info(BLUE + 'Random Seed: ' + ENDC + f"{args.seed} ")

    logger.info(BLUE + 'Device: ' + ENDC + f"{args.device} ")

    logger.info(BLUE + 'Model: ' + ENDC + f"{args.model_path} ")

    logger.info(BLUE + "Dataset: " + ENDC + f"{args.dataset_id}")

    logger.info(BLUE + "Metric: " + ENDC + f"{args.metric}")

    logger.info(BLUE + "Testing Starts!" + ENDC)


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

    print(model)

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
    

    def collect_flat_data(data_loader, max_samples=200):
        flat_list = []
        count = 0
        for batch in data_loader:
            if count >= max_samples:
                break
            # 移到 CPU 避免内存溢出
            batch = [item.cpu() if isinstance(item, torch.Tensor) else item for item in batch]
            visual, textual, prac, intere, wonder, score, user_info, label = batch

       

            combined = torch.cat([visual, textual, user_info, prac, intere, wonder], dim=1)  # [B, 3592]
            flat_list.append(combined)
            count += combined.size(0)
        
        X = torch.cat(flat_list, dim=0)[:max_samples].numpy()
        return X

    total_test_step = 0

    total_MAE = 0

    total_nMSE = 0

    total_SRC = 0

    total_MSE = 0

    print_init_msg(logger, args)

    model.eval()
    results = []
    with torch.no_grad():

        for batch in tqdm(test_data_loader, desc='Testing'):
            batch = [item.to(device) if isinstance(item, torch.Tensor) else item for item in batch]

            visual_feature, textual_feature, prac_feature_embedding, intere_feature_embedding, wonder_feature_embedding, score, user_info, label = batch

            output = model.forward(visual_feature, textual_feature, score, user_info, prac_feature_embedding, intere_feature_embedding, wonder_feature_embedding)

            output = output.to('cpu')

            label = label.to('cpu')

            output = np.array(output)
            Total_mean.append(np.mean(output))


            # for i in range(len(image_id)):
            #     results.append({
            #         'image_id': image_id[i],
            #         'predicted_score': output[i][0],
            #     })

            label = np.array(label)

            MAE = mean_absolute_error(label, output)

            SRC, _ = spearmanr(output, label)

            MSE = mean_squared_error(y_pred=output, y_true=label)

            nMSE = MSE / (label.std() ** 2)

            total_test_step += 1

            total_MAE += MAE

            total_SRC += SRC

            total_MSE += MSE

            total_nMSE += nMSE

    results_file = os.path.join(father_folder_name, folder_name, 'verison4train.json')

    # 转换NumPy类型为Python原生类型
    def convert_numpy_types(obj):
        if isinstance(obj, np.integer):
            return int(obj)
        elif isinstance(obj, np.floating):
            return float(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, np.bool_):
            return bool(obj)
        elif isinstance(obj, list):
            return [convert_numpy_types(item) for item in obj]
        elif isinstance(obj, dict):
            return {key: convert_numpy_types(value) for key, value in obj.items()}
        else:
            return obj

    with open(results_file, 'w', encoding='utf-8') as f:
        json.dump(convert_numpy_types(results), f, ensure_ascii=False, indent=4)

    logger.warning(
        f"[ Test Result ]:\n"
        f"{args.metric[0]} = {total_nMSE / total_test_step}\n"
        f"{args.metric[1]} = {total_SRC / total_test_step}\n"
        f"{args.metric[2]} = {total_MAE / total_test_step}\n"
        f"MSE = {total_MSE / total_test_step}\n"
    )

    logger.info("Test is ended!")
    logger.info("Total mean of test set is {}".format(np.mean(Total_mean)))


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
                        default=r"/data/Lushanhr/popularity/MMRA/baselines/CBAN_with_insight/train_results/train_InterpretableResidualFusion_ICIP_['nRMSE', 'SRC', 'MAE']_2025-11-29_15-38-56/trained_model/model_6.pth",
                        type=str, help='path of trained model')

    args = parser.parse_args()

    seed_init(args.seed)

    test(args)


if __name__ == "__main__":
    main()
