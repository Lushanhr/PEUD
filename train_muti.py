import logging
import os
import sys
import argparse
from datetime import datetime

import numpy as np
from tqdm import tqdm

import torch
from torch.optim import Adam, SGD
from torch.utils.data import DataLoader
from sklearn.metrics import mean_absolute_error, mean_squared_error
from scipy.stats import spearmanr
from dataset import MyData, custom_collate_fn
from model import CBAN
from model_demand_designed_by_doubao import GatedModel, SocialGatedModel, OnlyUser, GatedModel, CBAN, ResCBAN
import random

BLUE = '\033[94m'
ENDC = '\033[0m'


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


def print_init_msg(logger, args):
    logger.info(BLUE + 'Random Seed: ' + ENDC + f"{args.seed} ")

    logger.info(BLUE + 'Device: ' + ENDC + f"{args.device} ")

    logger.info(BLUE + 'Model: ' + ENDC + f"{args.model_id} ")

    logger.info(BLUE + "Dataset: " + ENDC + f"{args.dataset_id}")

    logger.info(BLUE + "Metric: " + ENDC + f"{args.metric}")

    logger.info(BLUE + "Optimizer: " + ENDC + f"{args.optim}(lr = {args.lr})")

    logger.info(BLUE + "Total Epoch: " + ENDC + f"{args.epochs} Turns")

    logger.info(BLUE + "Early Stop: " + ENDC + f"{args.early_stop_turns} Turns")

    logger.info(BLUE + "Batch Size: " + ENDC + f"{args.batch_size}")

    logger.info(BLUE + "Training Starts!" + ENDC)


def make_saving_folder_and_logger(args):
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")

    folder_name = f"train_{args.model_id}_{args.dataset_id}_{args.metric}_{timestamp}"

    father_folder_name = args.save

    if not os.path.exists(father_folder_name):
        os.makedirs(father_folder_name)

    folder_path = os.path.join(father_folder_name, folder_name)

    os.mkdir(folder_path)

    os.mkdir(os.path.join(folder_path, "trained_model"))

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

    return father_folder_name, folder_name, logger


def delete_model(father_folder_name, folder_name, min_turn):
    model_name_list = os.listdir(f"{father_folder_name}/{folder_name}/trained_model")

    for i in range(len(model_name_list)):

        if model_name_list[i] != f'model_{min_turn}.pth':
            os.remove(os.path.join(f'{father_folder_name}/{folder_name}/trained_model', model_name_list[i]))


def force_stop(msg):
    print(msg)

    sys.exit(1)


def run_one_epoch(model, loss_fn, optim, train_data_loader, valid_data_loader, device):
    # ========== 训练阶段 ==========
    model.train()
    min_train_loss = 1008611

    for batch in tqdm(train_data_loader, desc=f'Training Progress (Baseline Only: {True})'):
        batch = [item.to(device) if isinstance(item, torch.Tensor) else item for item in batch]
        visual_feature_embedding, textual_feature_embedding, prac_feature_embedding, intere_feature_embedding, wonder_feature_embedding, score, user_info, label = batch

        # 关键：传入 baseline_only
        output = model.forward(
            visual_feature_embedding, textual_feature_embedding, score, user_info,
            prac_feature_embedding, intere_feature_embedding, wonder_feature_embedding)

        loss = loss_fn(output, label)
        optim.zero_grad()
        loss.backward()
        optim.step()

        if min_train_loss > loss:
            min_train_loss = loss

    # ========== 验证阶段（始终用完整模型）==========
    total_test_step = 0
    total_MAE = 0
    total_nMSE = 0
    total_SRC = 0
    total_MSE = 0
    total_valid_loss = 0

    model.eval()
    with torch.no_grad():
        for batch in tqdm(valid_data_loader, desc='Validating Progress'):
            batch = [item.to(device) if isinstance(item, torch.Tensor) else item for item in batch]
            visual_feature_embedding, textual_feature_embedding, prac_feature_embedding, intere_feature_embedding, wonder_feature_embedding, score, user_info, label = batch

            # 验证时 always 使用完整模型（baseline_only=False）
            output = model.forward(
                visual_feature_embedding, textual_feature_embedding, score, user_info,
                prac_feature_embedding, intere_feature_embedding, wonder_feature_embedding
            )

            output = output.cpu().detach().numpy()
            label = label.cpu().detach().numpy()

            MAE = mean_absolute_error(label, output)
            SRC, _ = spearmanr(output, label)
            MSE = mean_squared_error(y_pred=output, y_true=label)
            nMSE = MSE / (label.std() ** 2)

            total_test_step += 1
            total_MAE += MAE
            total_SRC += SRC
            total_MSE += MSE
            total_nMSE += nMSE
            total_valid_loss += (MAE + nMSE)

    return (
        min_train_loss,
        total_valid_loss,
        total_nMSE / total_test_step,
        total_SRC / total_test_step,
        total_MAE / total_test_step,
        total_MSE / total_test_step
    )


def train_val(args):
    father_folder_name, folder_name, logger = make_saving_folder_and_logger(args)
    device = torch.device(args.device)

    # 数据加载
    train_data = MyData('data/SMPD_train_insight_score.pkl')
    valid_data = MyData('data/SMPD_val_insight_score.pkl')
    train_data_loader = DataLoader(dataset=train_data, batch_size=args.batch_size, collate_fn=custom_collate_fn)
    valid_data_loader = DataLoader(dataset=valid_data, batch_size=args.batch_size, collate_fn=custom_collate_fn)

    if args.loss == 'MSE':
        loss_fn = torch.nn.MSELoss()
    else:
        force_stop('Only MSE is supported for regression!')
    loss_fn.to(device)

    # ==============================
    # STAGE 1: Train OnlyUser (Baseline)
    # ==============================
    # logger.info(BLUE + "=== STAGE 1: Training OnlyUser (Baseline Model) ===" + ENDC)
    
    # baseline_model = OnlyUser().to(device)

    # # 优化器（可使用更高学习率）
    # stage1_lr = args.lr *  10.0
    # if args.optim == 'Adam':
    #     optim1 = Adam(baseline_model.parameters(), lr=stage1_lr)
    # elif args.optim == 'SGD':
    #     optim1 = SGD(baseline_model.parameters(), lr=stage1_lr)
    # else:
    #     force_stop('Invalid optimizer!')

    # min_valid_loss_s1 = float('inf')
    # patience_counter = 0
    # best_epoch_s1 = 0

    # epoch = 0
    # while True:
    #     epoch += 1
    #     logger.info(f"--- Stage1 Epoch {epoch} ---")

    #     train_loss, valid_loss, nRMSE, SRC, MAE, MSE = run_one_epoch(
    #         baseline_model, loss_fn, optim1, train_data_loader, valid_data_loader, device
    #     )

    #     logger.info(f"[Stage1 Epoch {epoch}] Train Loss: {train_loss:.6f}, Valid Loss: {valid_loss:.6f}")
    #     logger.warning(
    #         f"[Stage1 Test Result]:\n"
    #         f"nRMSE = {nRMSE}\nSRC = {SRC}\nMAE = {MAE}\nMSE = {MSE}"
    #     )

    #     if valid_loss < min_valid_loss_s1:
    #         min_valid_loss_s1 = valid_loss
    #         best_epoch_s1 = epoch
    #         patience_counter = 0
    #         # 保存最佳基线模型
    #         torch.save(baseline_model.state_dict(),
    #                    f"{father_folder_name}/{folder_name}/trained_model/stage1_best.pth")
    #     else:
    #         patience_counter += 1

    #     if patience_counter >= args.early_stop_turns or epoch >= args.epochs:
    #         logger.info(f"Stage 1 stopped at epoch {epoch} (best: {best_epoch_s1})")
    #         break

    # ==============================
    # STAGE 2: Train GatedModel (Full Model), initialized from baseline
    # ==============================
    logger.info(BLUE + "=== STAGE 2: Training GatedModel (Full Model) ===" + ENDC)

    full_model = ResCBAN().to(device)

    # 🔑 关键：将 OnlyUser 的权重迁移到 GatedModel.user_network
    # 因为结构完全一致，可以直接 load_state_dict
    baseline_model = torch.load(f"/data/Lushanhr/popularity/MMRA/baselines/CBAN_with_insight/train_results/train_DemandEnhancedPopPredModel_ViT_ICIP_['nRMSE', 'SRC', 'MAE']_2025-11-15_18-41-50/trained_model/model_169.pth", map_location=device, weights_only=False)

    # 提取 state_dict
    baseline_state = baseline_model.state_dict()


    model_dict = full_model.state_dict()
    user_network_dict = {k: v for k, v in baseline_state.items() if k.startswith('user_network.')}

    model_dict.update(user_network_dict)
    full_model.load_state_dict(model_dict)

    for param in full_model.user_network.parameters():
        param.requires_grad = False

    print("User network weights frozen!")

    logger.info("✅ Successfully loaded baseline weights into GatedModel.user_network")

    # 使用原始学习率
    if args.optim == 'Adam':
        optim2 = Adam(full_model.parameters(), lr=args.lr)
    elif args.optim == 'SGD':
        optim2 = SGD(full_model.parameters(), lr=args.lr)

    min_valid_loss_s2 = float('inf')
    min_turn = 0
    patience_counter = 0

    for epoch in range(args.epochs):
        current_epoch = epoch + 1
        logger.info(f"--- Stage2 Epoch {current_epoch} ---")

        train_loss, valid_loss, nRMSE, SRC, MAE, MSE = run_one_epoch(
            full_model, loss_fn, optim2, train_data_loader, valid_data_loader, device
        )

        logger.info(f"[Stage2 Epoch {current_epoch}] Train Loss: {train_loss:.6f}, Valid Loss: {valid_loss:.6f}")
        logger.warning(
            f"[Stage2 Test Result]:\n"
            f"nRMSE = {nRMSE}\nSRC = {SRC}\nMAE = {MAE}\nMSE = {MSE}"
        )

        if valid_loss < min_valid_loss_s2:
            min_turn = current_epoch
            min_valid_loss_s2 = valid_loss
            patience_counter = 0
            torch.save(full_model,
                       f"{father_folder_name}/{folder_name}/trained_model/best_model.pth")
        else:
            patience_counter += 1

        logger.critical(
            f"Current Best Total Loss comes from Epoch {min_turn} , min_total_loss = {min_valid_loss_s2}")

        if patience_counter >= args.early_stop_turns:
            logger.info(f"Stage 2 early stopping at epoch {current_epoch}")
            break

    logger.info("🎉 Two-stage training completed successfully!" + ENDC)


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument('--seed', default='2024', type=str, help='value of random seed')

    parser.add_argument('--device', default='cuda:0', type=str, help='device used in training')

    parser.add_argument('--metric', default=['nRMSE', 'SRC', 'MAE'], type=list, help='the judgement of the testing')

    parser.add_argument('--save', default='train_results', type=str, help='folder to save the results')

    parser.add_argument('--epochs', default=200, type=int, help='max number of training epochs')

    parser.add_argument('--batch_size', default=64, type=int, help='training batch size')

    parser.add_argument('--early_stop_turns', default=20, type=int, help='early stop turns of training')

    parser.add_argument('--loss', default='MSE', type=str, help='loss function, options: BCE, MSE')

    parser.add_argument('--optim', default='Adam', type=str, help='optim, options: SGD, Adam')

    parser.add_argument('--lr', default=1e-3, type=float, help='learning rate')

    parser.add_argument('--dataset_id', default='ICIP', type=str,
                        help='id of dataset, options: MicroLens100k, NUS')

    parser.add_argument('--dataset_path', default=r'/data/Lushanhr/popularity/MMRA/data', type=str,
                        help='path of dataset')

    parser.add_argument('--model_id', default='DemandEnhancedPopPredModel_ViT', type=str, help='id of model')

    parser.add_argument('--latent_dim', default=50, type=int, help='latent dimension of each modal')

    parser.add_argument('--feature_dim', default=768, type=int, help='feature dimension of each modal')

    args = parser.parse_args()

    seed_init(args.seed)

    train_val(args)


if __name__ == '__main__':
    main()
