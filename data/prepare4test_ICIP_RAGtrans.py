import os
os.environ["CUDA_VISIBLE_DEVICES"]="0"
import json
import pickle
import pandas as pd
import torch
from angle_emb import AnglE
import numpy as np
from tqdm import tqdm
import time
from sentence_transformers import SentenceTransformer
from towhee import AutoPipes



train_path = "/data/Lushanhr/popularity/skapp/datasets/ICIP/train.pkl"
train_save_path = "/data/Lushanhr/popularity/MMRA/baselines/CBAN_with_insight/train_RAGtrans.pkl"
test_path = "/data/Lushanhr/popularity/skapp/datasets/ICIP/test.pkl"
test_save_path = "/data/Lushanhr/popularity/MMRA/baselines/CBAN_with_insight/test_RAGtrans.pkl"
valid_path = "/data/Lushanhr/popularity/skapp/datasets/ICIP/valid.pkl"
valid_save_path = "/data/Lushanhr/popularity/MMRA/baselines/CBAN_with_insight/valid_RAGtrans.pkl"

model = SentenceTransformer('all-MiniLM-L6-v2').cuda()
embedding_pipeline = AutoPipes.pipeline('towhee/image-embedding-resnet50')




def text_embedding(text):
    
    title_embedding = model.encode(text)

    return title_embedding

def img_embedding(img_path):

    
    embedding = embedding_pipeline(img_path)

    return embedding.get()



def textual_feature_extraction(df):

    practical_feature_list = []

    for index, row in tqdm(df.iterrows(), total=len(df), desc='Textual Feature Extraction'):
        text = row['practicial_insight']
        textual_feature = text_embedding(text)
        print(type(textual_feature))
        practical_feature_list.append(textual_feature)

    df['practical_feature_embedding'] = practical_feature_list

    interesting_feature_list = []

    for index, row in tqdm(df.iterrows(), total=len(df), desc='Textual Feature Extraction'):
        text = row['interesting_insight']
        textual_feature = text_embedding(text)
        interesting_feature_list.append(textual_feature)

    df['interesting_feature_embedding'] = interesting_feature_list

    wonder_feature_list = []

    for index, row in tqdm(df.iterrows(), total=len(df), desc='Textual Feature Extraction'):
        text = row['wonder_insight']
        textual_feature = text_embedding(text)
        wonder_feature_list.append(textual_feature)

    df['wonder_feature_embedding'] = wonder_feature_list


    return df

def replaceTextEmbedding(df_path):
    df = pd.read_pickle(df_path)
    textual_feature_list = []

    for index, row in tqdm(df.iterrows(), total=len(df), desc='Textual Feature Extraction'):
        text = row['text']
        textual_feature = text_embedding(text)
        textual_feature_list.append(textual_feature)

    df['textual_feature_embedding'] = textual_feature_list

    return df

def replaceImageEmbedding(df_path):

    df = pd.read_pickle(df_path)

    visual_feature_list = []

    img_base_path = "/data/Lushanhr/popularity/data/ICIP/train_imgs"

    for index, row in tqdm(df.iterrows(), total=len(df), desc='Image Feature Extraction'):
        img_path = os.path.join(img_base_path, f"{row['image_id']}.jpg")
        img_embedding_feature = img_embedding(img_path)
        visual_feature_list.append(img_embedding_feature)

    df['visual_feature_embedding_cls'] = visual_feature_list

    return df

def addInsightAndRate(df_path):
    insight_folder_path = '/data/Lushanhr/popularity/social_simulator/ICIP/no_social_insights'

    meta_data = pd.read_pickle(df_path)
    print(meta_data.columns)

    ids = meta_data["image_id"]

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
        

def addUserInfo(df_path):

    df = pd.read_pickle(df_path)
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
    def make_user_info(image_id):
        user_id = pic2User.get(str(image_id))
        if user_id is None or user_id not in user_dict:
            # 缺失用户：返回全零
            return [0., 0., 0., 0., 0., 0., 0., 0.]
        return user_dict[user_id]

    df['user_info'] = df['image_id'].apply(make_user_info)
    return df

def delOtherFeatures(df_path):
    df = pd.read_pickle(df_path)
    columns_to_save = [
        'image_id', 'visual_feature_embedding_cls', 'textual_feature_embedding',
        'practical_feature_embedding', 'interesting_feature_embedding',
        'wonder_feature_embedding', 'rates', 'user_info', 'label', 'text'
    ]
    df = df[columns_to_save]
    return df



if __name__ == '__main__':
    
    # df_train = replaceImageEmbedding(train_path)
    # df_train.to_pickle(train_save_path)
    # df_train = replaceTextEmbedding(train_save_path)
    # df_train.to_pickle(train_save_path)
    # df_train = addInsightAndRate(train_save_path)
    # df_train.to_pickle(train_save_path)
    # df_train = addUserInfo(train_save_path)
    # df_train.to_pickle(train_save_path)
    # df_train = delOtherFeatures(train_save_path)
    # df_train.to_pickle(train_save_path)


    df_valid = replaceImageEmbedding(valid_path)
    df_valid.to_pickle(valid_save_path)
    df_valid = replaceTextEmbedding(valid_save_path)
    df_valid.to_pickle(valid_save_path)
    df_valid = addInsightAndRate(valid_save_path)
    df_valid.to_pickle(valid_save_path)
    df_valid = addUserInfo(valid_save_path)
    df_valid.to_pickle(valid_save_path)
    df_valid = delOtherFeatures(valid_save_path)
    df_valid.to_pickle(valid_save_path)

    df_test = replaceImageEmbedding(test_path)
    df_test.to_pickle(test_save_path)
    df_test = replaceTextEmbedding(test_save_path)
    df_test.to_pickle(test_save_path)
    df_test = addInsightAndRate(test_save_path)
    df_test.to_pickle(test_save_path)
    df_test = addUserInfo(test_save_path)
    df_test.to_pickle(test_save_path)
    df_test = delOtherFeatures(test_save_path)
    df_test.to_pickle(test_save_path)   




    