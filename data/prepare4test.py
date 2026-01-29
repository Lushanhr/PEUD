import os
os.environ["CUDA_VISIBLE_DEVICES"]="3"
import json
import pickle
import pandas as pd
import torch
from angle_emb import AnglE
import numpy as np
from tqdm import tqdm
import time

train_path = "/data/Lushanhr/popularity/MMRA/data/ICIP/train.pkl"
test_path = "/data/Lushanhr/popularity/MMRA/data/ICIP/test.pkl"
valid_path = "/data/Lushanhr/popularity/MMRA/data/ICIP/valid.pkl"

def load_angle_bert_model():

    angle = AnglE.from_pretrained('SeanLee97/angle-bert-base-uncased-nli-en-v1', pooling_strategy='cls_avg').cuda()

    return angle


def angle_bert_textual_feature_extraction(angle, text):

    text_embedding = angle.encode(text, to_numpy=True)

    return (text_embedding[0]).tolist()

def textual_feature_extraction(df):
    angle_bert_model = load_angle_bert_model()

    practical_feature_list = []

    for index, row in tqdm(df.iterrows(), total=len(df), desc='Textual Feature Extraction'):
        text = row['practicial_insight']
        textual_feature = angle_bert_textual_feature_extraction(angle_bert_model, text)
        practical_feature_list.append(textual_feature)

    df['practical_feature_embedding'] = practical_feature_list

    interesting_feature_list = []

    for index, row in tqdm(df.iterrows(), total=len(df), desc='Textual Feature Extraction'):
        text = row['interesting_insight']
        textual_feature = angle_bert_textual_feature_extraction(angle_bert_model, text)
        interesting_feature_list.append(textual_feature)

    df['interesting_feature_embedding'] = interesting_feature_list

    wonder_feature_list = []

    for index, row in tqdm(df.iterrows(), total=len(df), desc='Textual Feature Extraction'):
        text = row['wonder_insight']
        textual_feature = angle_bert_textual_feature_extraction(angle_bert_model, text)
        wonder_feature_list.append(textual_feature)

    df['wonder_feature_embedding'] = wonder_feature_list


    return df

def addInsightAndRate(data_split):
    insight_folder_path = '/data/Lushanhr/popularity/social_simulator/ICIP/no_social_insights'

    meta_data = pd.read_pickle(data_split)

    ids = meta_data["item_id"]

    practicial_insights = []
    interesting_insights = []
    wonder_insights = []
    rates = []
    ERROR = 0

    for idx, id in enumerate(ids):
        json_path = os.path.join(insight_folder_path, f'{id}.json')
        if not os.path.exists(json_path):
            # print(f"{id} WRong")
            ERROR += 1
            continue
        with open(json_path, 'r', encoding='utf-8') as f:
            insight = json.load(f)

        usefulness = int(insight['usefulness'])
        fun = int(insight['fun'])
        novelty = int(insight['novelty'])   

        rates.append([usefulness, fun, novelty])

        practicial = insight['usefulness_analysis']
        interesting = insight['fun_analysis']
        wonder = insight['novelty_analysis']

        practicial_insights.append(practicial)
        interesting_insights.append(interesting)
        wonder_insights.append(wonder)


    meta_data['practicial_insight'] = practicial_insights
    meta_data['interesting_insight'] = interesting_insights
    meta_data['wonder_insight'] = wonder_insights
    meta_data['rates'] = rates


    df = textual_feature_extraction(meta_data)

    print(ERROR)
    print(len(ids))
    return df
        

def addUserInfo(df):
    print(df.columns)

    users = pd.read_csv("/data/Lushanhr/popularity/data/ICIP/users_TRAIN.csv")
    header = pd.read_csv("/data/Lushanhr/popularity/data/ICIP/headers_TRAIN.csv")

    # 图片ID → 用户ID 映射
    pic2User = {str(row['FlickrId']): str(row['UserId']) for _, row in header.iterrows()}

    # ---- ✅ 用户特征构建 + 归一化 ----
    user_dict = {}
    for _, row in users.iterrows():
        # 提取原始值
        ispro = float(row.get('Ispro', 0))
        hasstats = float(row.get('HasStats', 0))

        # 对数值型字段进行安全 log 缩放（防止数值过大）
        contacts = np.log1p(max(0, row.get('Contacts', 0))) / 10.0
        photocount = np.log1p(max(0, row.get('PhotoCount', 0))) / 10.0
        meanviews = np.log1p(max(0, row.get('MeanViews', 0))) / 10.0
        groupcount = np.log1p(max(0, row.get('GroupsCount', 0))) / 10.0
        groupavgmembers = np.log1p(max(0, row.get('GroupsAvgMembers', 0))) / 10.0
        groupsavgpictures = np.log1p(max(0, row.get('GroupsAvgPictures', 0))) / 10.0

        # 限制在 [0, 1]
        contacts = np.clip(contacts, 0, 1)
        photocount = np.clip(photocount, 0, 1)
        meanviews = np.clip(meanviews, 0, 1)
        groupcount = np.clip(groupcount, 0, 1)
        groupavgmembers = np.clip(groupavgmembers, 0, 1)
        groupsavgpictures = np.clip(groupsavgpictures, 0, 1)

        user_dict[str(row['UserId'])] = [
            ispro, hasstats, contacts, photocount, meanviews, groupcount, groupavgmembers, groupsavgpictures
        ]

    # ---- 为 df 每一行构建 user_info ----
    def make_user_info(item_id):
        user_id = pic2User.get(str(item_id))
        if user_id is None or user_id not in user_dict:
            # 缺失用户：返回全零
            return [0., 0., 0., 0., 0., 0., 0., 0.]
        return user_dict[user_id]

    df['user_info'] = df['item_id'].apply(make_user_info)
    return df


def addUserInfoSMPD(df):


    with open("data/data_smp/train_all_json/train_user_data.json", 'r') as f:
        userData = json.load(f)

    # dict_keys(['photo_firstdatetaken', 'location_description', 'photo_count', 'ispro', 'user_description', 'canbuypro', 'timezone_timezone_id', 'photo_firstdate', 'timezone_offset'])

    user_dict = {}
    for item in userData:
        ispro = float(item['ispro'])
        canbuypro = float(item['canbuypro'])        
        photo_count = np.log1p(max(0, item['photo_count'])) / 10.0



def split(df):
    train_df = df.sample(frac=0.8, random_state=42)
    test_df = df.drop(train_df.index)

    train_df = train_df.reset_index(drop=True)
    test_df = test_df.reset_index(drop=True)
    print("训练集大小:", len(train_df))
    print("测试集大小:", len(test_df))
    
    return train_df, test_df



if __name__ == '__main__':
    # df_train = addInsightAndRate(train_path)
    # df_train = pd.read_pickle('/data/Lushanhr/popularity/MMRA/baselines/CBAN_with_insight/data/train_insight_score.pkl')
    # df_train = addUserInfo(df_train)
    df_valid = addInsightAndRate(valid_path)
    df_valid = addUserInfo(df_valid)
    # df_test = addInsightAndRate(test_path)
    # df_test = pd.read_pickle('/data/Lushanhr/popularity/MMRA/baselines/CBAN_with_insight/data/test_insight_score.pkl')
    # df_test = addUserInfo(df_test)

    # train_insight_path = train_path.replace('train', 'train_insight_score')
    # valid_insight_path = valid_path.replace('valid', 'valid_insight')
    # test_insight_path = test_path.replace('test', 'test_insight_score')
   

    # 保存最终的DataFrame为pickle文件
    # with open('/data/Lushanhr/popularity/MMRA/baselines/CBAN_with_insight/data/train_insight_score.pkl', 'wb') as f:
    #     pickle.dump(df_train, f)

    with open('/data/Lushanhr/popularity/MMRA/baselines/CBAN_with_insight/data/val_insight_score.pkl', 'wb') as f:
        pickle.dump(df_valid, f)

    # with open('/data/Lushanhr/popularity/MMRA/baselines/CBAN_with_insight/data/test_insight_score.pkl', 'wb') as f:
    #     pickle.dump(df_test, f)


    # with open('verison4train.pkl', 'rb') as f:
    #     df666 = pickle.load(f)

    # print(df666['id'])

    # df = justReplaceForMMRA()
    # with open('dirct4MMRATest.pkl', 'wb') as f:
    #     pickle.dump(df, f)
    


    # df_score = addScore("/data/Lushanhr/popularity/MMRA/data/ICIP/test_insight_2001.pkl")

    # df_score.to_pickle("test_insight_score_2001.pkl")

    # train_df, test_df = split(df_score)

    # train_df.to_pickle("dataset_insight_score_2001_train.pkl")
    # test_df.to_pickle("dataset_insight_score_2001_test.pkl")


    