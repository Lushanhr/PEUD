import logging
import os
import sys
import argparse
from datetime import datetime

import numpy as np
from tqdm import tqdm

import torch
from torch.optim import Adam, SGD, AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, ReduceLROnPlateau
from torch.utils.data import DataLoader
from sklearn.metrics import mean_absolute_error, mean_squared_error
from scipy.stats import spearmanr
from dataset import MyData, custom_collate_fn
from model import CBAN
from final_model import SocialReviewResCBAN, SocialGatedModel, MySocial, SoicalImproveDoubleResCBAN, SocialReviewResTransformer, MySocialTransformer, AdvancedMultimodalFusion, AblatedMultimodalFusion, NoResidualFusion, StaticResidualFusion, InterpretableResidualFusion, NoSocialInterpretableResidualFusion, NoSocialStaticResidualFusion, NoResidualFinalModel, NoSocialFinalModel, FinalModel, noPrac, NoIntere, NoWonder, NoAdapt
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


def train_val(args):
    father_folder_name, folder_name, logger = make_saving_folder_and_logger(args)

    device = torch.device(args.device)

    if args.du == 13:

        train_data = MyData('data/SMPD_train_RAGtrans_tmp.pkl')

        valid_data = MyData('data/SMPD_valid_RAGtrans_tmp.pkl')

    elif args.du == 8:

        train_data = MyData('data/train_RAGtrans.pkl')

        valid_data = MyData('data/valid_RAGtrans.pkl')       

    train_data_loader = DataLoader(dataset=train_data, batch_size=args.batch_size, collate_fn=custom_collate_fn)

    valid_data_loader = DataLoader(dataset=valid_data, batch_size=args.batch_size, collate_fn=custom_collate_fn)


    if args.model_id == 'SocialReviewResCBAN':
        model = SocialReviewResCBAN()
    if args.model_id == 'SocialGatedModel':
        model = SocialGatedModel()
    if args.model_id == 'MySocial':
        model = MySocial()
    if args.model_id == 'SoicalImproveDoubleResCBAN':
        model = SoicalImproveDoubleResCBAN()
    if args.model_id == 'SocialReviewResTransformer':
        model = SocialReviewResTransformer()
    if args.model_id == 'MySocialTransformer':
        model = MySocialTransformer()
    if args.model_id == 'AdvancedMultimodalFusion':
        model = AdvancedMultimodalFusion()
    if args.model_id == 'AblatedMultimodalFusion':
        model = AblatedMultimodalFusion()
    if args.model_id == 'NoResidualFusion':
        model = NoResidualFusion(hidden_dim=args.hidden_dim, du = args.du, dropout = args.dropout)
    if args.model_id == 'StaticResidualFusion':
        model = StaticResidualFusion(hidden_dim=args.hidden_dim,  du = args.du, dropout = args.dropout)
    if args.model_id == 'InterpretableResidualFusion':
        model = InterpretableResidualFusion(hidden_dim=args.hidden_dim,  du = args.du, dropout = args.dropout)
    if args.model_id == 'NoSocialInterpretableResidualFusion':
        model = NoSocialInterpretableResidualFusion(hidden_dim=args.hidden_dim,  du = args.du, dropout = args.dropout)
    if args.model_id == 'NoSocialStaticResidualFusion':
        model = NoSocialStaticResidualFusion(hidden_dim=args.hidden_dim)
    if args.model_id == 'NoResidualFinalModel':
        model = NoResidualFinalModel(hidden_dim=args.hidden_dim,  du = args.du, dropout = args.dropout)
    if args.model_id == 'NoSocialFinalModel':
        model = NoSocialFinalModel(hidden_dim=args.hidden_dim)
    if args.model_id == 'FinalModel':
        model = FinalModel(hidden_dim=args.hidden_dim)
    if args.model_id == 'noPrac':
        model = noPrac(hidden_dim=args.hidden_dim, du = args.du, dropout = args.dropout)
    if args.model_id == 'NoIntere':
        model = NoIntere(hidden_dim=args.hidden_dim, du = args.du, dropout = args.dropout)
    if args.model_id == 'NoWonder':
        model = NoWonder(hidden_dim=args.hidden_dim, du = args.du, dropout = args.dropout)
    if args.model_id == 'NoAdapt':
        model = NoAdapt(hidden_dim=args.hidden_dim, du = args.du, dropout = args.dropout)

    

    model = model.to(device)

    if args.loss == 'BCE':

        loss_fn = torch.nn.BCELoss()

    elif args.loss == 'MSE':

        loss_fn = torch.nn.MSELoss()

    else:

        force_stop('Invalid parameter loss!')

    loss_fn.to(device)

    # if args.optim == 'Adam':

    #     optim = Adam(model.parameters(), args.lr)

    # elif args.optim == 'SGD':

    #     optim = SGD(model.parameters(), args.lr)

    # else:

    #     force_stop('Invalid parameter optim!')

    optim = AdamW(model.parameters(), args.lr, weight_decay=args.weight_decay)

    # optim = Adam(model.parameters(), args.lr)

    scheduler = CosineAnnealingLR(optim, 
                                  T_max=200, # 衰减周期，通常设置为总的 epoch 数
                                  eta_min=1e-6)          # 最小学习率 (可选)

    min_total_valid_loss = 1008611

    min_turn = 0

    print_init_msg(logger, args)

    for i in range(args.epochs):

        logger.info(f"-----------------------------------Epoch {i + 1} Start!-----------------------------------")

        min_train_loss, total_valid_loss, nRMSE, SRC, MAE, MSE = run_one_epoch(model, loss_fn, optim, scheduler, train_data_loader, valid_data_loader,
                                                         device)

        logger.info(f"[ Epoch {i + 1} (train) ]: loss = {min_train_loss}")

        logger.info(f"[ Epoch {i + 1} (valid) ]: total_loss = {total_valid_loss}")

        logger.warning(
            f"[ Test Result ]:\n"
            f"{args.metric[0]} = {nRMSE}\n"
            f"{args.metric[1]} = {SRC}\n"
            f"{args.metric[2]} = {MAE}\n"
            f"MSE = {MSE}\n"
        )

        logger.info("Test is ended!")

        if total_valid_loss < min_total_valid_loss:
            min_total_valid_loss = total_valid_loss

            min_turn = i + 1

        logger.critical(
            f"Current Best Total Loss comes from Epoch {min_turn} , min_total_loss = {min_total_valid_loss}")

        torch.save(model, f"{father_folder_name}/{folder_name}/trained_model/model_{i + 1}.pth")

        logger.info("Model has been saved successfully!")

        if (i + 1) - min_turn > args.early_stop_turns:
            break

    delete_model(father_folder_name, folder_name, min_turn)

    logger.info(BLUE + "Training is ended!" + ENDC)


    if args.du == 8:
        test_data = MyData("data/test_RAGtrans.pkl")
    elif args.du == 13:
        test_data = MyData("data/SMPD_test_RAGtrans_tmp.pkl")

    test_data_loader = DataLoader(dataset=test_data, batch_size=len(test_data), collate_fn=custom_collate_fn)


    total_test_step = 0

    total_MAE = 0

    total_nMSE = 0

    total_SRC = 0

    total_MSE = 0
    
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

    logger.warning(
        f"[ Test Result ]:\n"
        f"{args.metric[0]} = {total_nMSE / total_test_step}\n"
        f"{args.metric[1]} = {total_SRC / total_test_step}\n"
        f"{args.metric[2]} = {total_MAE / total_test_step}\n"
        f"MSE = {total_MSE / total_test_step}\n"
    )

    logger.info("Test is ended!")


def run_one_epoch(model, loss_fn, optim, scheduler, train_data_loader, valid_data_loader, device):
    model.train()

    min_train_loss = 1008611

    for batch in train_data_loader:

        batch = [item.to(device) if isinstance(item, torch.Tensor) else item for item in batch]

        visual_feature_embedding, textual_feature_embedding, prac_feature_embedding, intere_feature_embedding, wonder_feature_embedding, score, user_info, label = batch

        # print("user_info:", user_info)
        # print("user_info mean:", user_info.mean().item(), "std:", user_info.std().item())
        # print("user_info min/max:", user_info.min().item(), user_info.max().item())

        output = model.forward(visual_feature_embedding, textual_feature_embedding, score, user_info, prac_feature_embedding, intere_feature_embedding, wonder_feature_embedding)

        loss = loss_fn(output, label)

        optim.zero_grad()

        loss.backward()

        optim.step()

        if min_train_loss > loss:
            min_train_loss = loss


    total_test_step = 0

    total_MAE = 0

    total_nMSE = 0

    total_SRC = 0

    total_MSE = 0

    model.eval()

    total_valid_loss = 0

    with torch.no_grad():

        for batch in valid_data_loader:
            batch = [item.to(device) if isinstance(item, torch.Tensor) else item for item in batch]

            visual_feature_embedding, textual_feature_embedding, prac_feature_embedding, intere_feature_embedding, wonder_feature_embedding, score, user_info, label = batch

            output = model.forward(visual_feature_embedding, textual_feature_embedding, score, user_info, prac_feature_embedding, intere_feature_embedding, wonder_feature_embedding)

            output = output.to('cpu')

            label = label.to('cpu')

            # 如果是 PyTorch Tensor
            output = output.detach().cpu().numpy()
            label = label.detach().cpu().numpy()
            MAE = mean_absolute_error(label, output)

            SRC, _ = spearmanr(output, label)

            MSE = mean_squared_error(y_pred=output, y_true=label)

            nMSE = MSE / (label.std() ** 2)

            total_test_step += 1


            total_MAE += MAE

            total_SRC += SRC

            total_MSE += MSE

            total_nMSE += nMSE            

            # nMSE = np.mean(np.square(output - label)) / (label.std() ** 2)

            loss = MAE + nMSE

            total_valid_loss += loss

    scheduler.step()

    print(f" LR is now {optim.param_groups[0]['lr']:.6f}")

    return min_train_loss, total_valid_loss, total_nMSE / total_test_step, total_SRC / total_test_step, total_MAE / total_test_step, total_MSE / total_test_step





def main():
    parser = argparse.ArgumentParser()

    parser.add_argument('--seed', default='2024', type=str, help='value of random seed')

    parser.add_argument('--device', default='cuda:2', type=str, help='device used in training')

    parser.add_argument('--metric', default=['nRMSE', 'SRC', 'MAE'], type=list, help='the judgement of the testing')

    parser.add_argument('--save', default='train_results', type=str, help='folder to save the results')

    parser.add_argument('--epochs', default=200, type=int, help='max number of training epochs')

    parser.add_argument('--batch_size', default=256, type=int, help='training batch size')

    parser.add_argument('--early_stop_turns', default=10, type=int, help='early stop turns of training')

    parser.add_argument('--loss', default='MSE', type=str, help='loss function, options: BCE, MSE')

    parser.add_argument('--optim', default='Adam', type=str, help='optim, options: SGD, Adam')

    parser.add_argument('--lr', default=1e-4, type=float, help='learning rate')

    parser.add_argument('--weight_decay', default=1e-5, type=float, help='weight decay')

    parser.add_argument('--dataset_id', default='ICIP', type=str,
                        help='id of dataset, options: MicroLens100k, NUS')

    parser.add_argument('--dataset_path', default=r'/data/Lushanhr/popularity/MMRA/data', type=str,
                        help='path of dataset')

    parser.add_argument('--model_id', default='DemandEnhancedPopPredModel_ViT', type=str, help='id of model')

    parser.add_argument('--latent_dim', default=50, type=int, help='latent dimension of each modal')

    parser.add_argument('--feature_dim', default=768, type=int, help='feature dimension of each modal')

    parser.add_argument('--hidden_dim', default=128, type=int, help='hidden dimension of each modal')
    parser.add_argument('--du', default=13, type=int, help='hidden dimension of user')

    parser.add_argument('--dropout', default=0.3, type=float, help='dropout rate')

    args = parser.parse_args()

    seed_init(args.seed)

    train_val(args)


if __name__ == '__main__':
    main()
