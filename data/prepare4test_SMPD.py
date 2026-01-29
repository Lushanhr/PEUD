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
import datetime

train_path = "/data/Lushanhr/popularity/skapp/datasets/SMPD/train.pkl"
test_path = "/data/Lushanhr/popularity/skapp/datasets/SMPD/test.pkl"
valid_path = "/data/Lushanhr/popularity/skapp/datasets/SMPD/valid.pkl"

def load_angle_bert_model():

    angle = AnglE.from_pretrained('SeanLee97/angle-bert-base-uncased-nli-en-v1', pooling_strategy='cls_avg').cuda()

    return angle


def angle_bert_textual_feature_extraction(angle, text):

    text_embedding = angle.encode(text, to_numpy=True)

    return (text_embedding[0]).tolist()

def textual_feature_extraction(df):
    angle_bert_model = load_angle_bert_model()

    practical_feature_list = []


    wonder_feature_list = []

    for index, row in tqdm(df.iterrows(), total=len(df), desc='Textual Feature Extraction'):
        text = str(row['wonder_insight'])
        textual_feature = angle_bert_textual_feature_extraction(angle_bert_model, text)
        wonder_feature_list.append(textual_feature)

    df['wonder_feature_embedding'] = wonder_feature_list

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




    return df

def addInsightAndRate(data_split):
    insight_folder_path = '/data/Lushanhr/popularity/social_simulator/SMPD/no_social_insights'

    meta_data = pd.read_pickle(data_split)

    ids = meta_data["img_path"]

    practicial_insights = []
    interesting_insights = []
    wonder_insights = []
    rates = []
    ERROR = 0

    for idx, id in enumerate(ids):
        real_id = id.split('.')[0].replace('/', '_')
        json_path = os.path.join(insight_folder_path, f'{real_id}.json')
        # print(real_id)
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
        



def date_string_to_utc_timestamp(date_string, format="%Y%m%d%H"):
    """将日期字符串转换为UTC时间戳"""
    print(date_string)
    dt = datetime.datetime.strptime(str(date_string), format)
    return dt.replace(tzinfo=None).timestamp()  # 移除时区信息，转换为时间戳

def parse_float_list(s: str) -> list[float]:
    """
    将逗号分隔的浮点数字符串转换为 float 列表。
    
    Args:
        s (str): 形如 "0.1,-0.2,3.14" 的字符串
    
    Returns:
        List[float]: 对应的浮点数列表
    
    Raises:
        ValueError: 如果字符串中包含非数字内容
    """
    if not isinstance(s, str):
        raise TypeError("Input must be a string.")
    return [float(x.strip()) for x in s.split(',')]

def addUserInfo(df):
    BLANK = 0

    print(df.columns)

    csv_path = "/data/Lushanhr/popularity/data/data_smp/all_data.csv"
    all_df = pd.read_csv(csv_path)

    # dict_keys(['photo_firstdatetaken', 'location_description', 'photo_count', 'ispro', 'user_description', 'canbuypro', 'timezone_timezone_id', 'photo_firstdate', 'timezone_offset'])

    path2user = {}
    user_null = 0
    location_null = 0

    for _, row in all_df.iterrows():
        path = row['img_file']
        ispro = float(row['ispro'])
        canbuypro = float(row['canbuypro'])        
        photo_count = np.log1p(max(0, float(row['photo_count']))) / 10.0
        current_timestamp = datetime.datetime.now(datetime.timezone.utc).timestamp() 

        photo_firstdatetaken = row['photo_firstdatetaken']
        # print(photo_firstdatetaken)
        # photo_firstdatetaken = date_string_to_utc_timestamp(photo_firstdatetaken)

        # photo_firstdatetaken = (current_timestamp - photo_firstdatetaken) / (24 * 3600)
        # photo_firstdatetaken = np.log1p(max(0, photo_firstdatetaken))  # 避免负值，再 log       


        raw_date = row['photo_firstdate']
        if pd.isna(raw_date) or raw_date == '' or raw_date == 'None':
            photo_firstdate = 0
            BLANK += 1
        else:
            photo_firstdate = float(raw_date)
        photo_firstdate = (current_timestamp - photo_firstdate) / (24 * 3600)
        photo_firstdate = np.log1p(max(0, photo_firstdate))  # 避免负值，再 log

        timezone_timezone_id = float(row['timezone_timezone_id'])
        timezone_offset = float(row['timezone_offset'])

        totalViews = np.log1p(max(0, float(row['totalViews']))) / 10.0
        totalTags = np.log1p(max(0, float(row['totalTags']))) / 10.0
        totalGeotagged = np.log1p(max(0, float(row['totalGeotagged']))) / 10.0
        totalFaves = np.log1p(max(0, float(row['totalFaves']))) / 10.0
        totalInGroup = np.log1p(max(0, float(row['totalInGroup']))) / 10.0
        photoCount = np.log1p(max(0, float(row['photoCount']))) / 10.0
        followerCount = np.log1p(max(0, float(row['followerCount']))) / 10.0
        followingCount = np.log1p(max(0, float(row['followingCount']))) / 10.0

        totalViews = np.clip(totalViews, 0, 1)
        totalTags = np.clip(totalTags, 0, 1)
        totalGeotagged = np.clip(totalGeotagged, 0, 1)
        totalFaves = np.clip(totalFaves, 0, 1)
        totalInGroup = np.clip(totalInGroup, 0, 1)
        photoCount = np.clip(photoCount, 0, 1)
        followerCount = np.clip(followerCount, 0, 1)
        followingCount = np.clip(followingCount, 0, 1)



        # user_description = row['user_description']

        # try:
        #     location_description = parse_float_list(location_description)
        # except Exception as e:
        #     print("Error!")
        #     print(location_description)

        # user_description = parse_float_list(user_description)

        path2user[path] = [
            ispro, canbuypro, timezone_timezone_id, totalViews, totalTags, totalGeotagged, totalFaves, totalInGroup, photoCount, followerCount, followingCount
        ]

        
    print(f"User NUll: {user_null}")
    print(f"Location NUll: {location_null}")
    print(BLANK)

    # ---- 为 df 每一行构建 user_info ----
    def make_user_info(item_id):
        return path2user[item_id]

    df['user_info'] = df['img_path'].apply(make_user_info)
    return df







if __name__ == '__main__':

    train_save_path = "/data/Lushanhr/popularity/MMRA/baselines/CBAN_with_insight/data/SMPD_train_insight_score.pkl"
    val_save_path = '/data/Lushanhr/popularity/MMRA/baselines/CBAN_with_insight/data/SMPD_val_insight_score.pkl'
    test_save_path = '/data/Lushanhr/popularity/MMRA/baselines/CBAN_with_insight/data/SMPD_test_insight_score.pkl'

    df_train = pd.read_pickle(train_save_path)
    df_valid = pd.read_pickle(val_save_path)
    df_test = pd.read_pickle(test_save_path)


    # df_train = addInsightAndRate(train_path)
    df_train = addUserInfo(df_train)
    # df_valid = addInsightAndRate(valid_path)
    df_valid = addUserInfo(df_valid)
    # df_test = addInsightAndRate(test_path)
    # df_test = pd.read_pickle('/data/Lushanhr/popularity/MMRA/baselines/CBAN_with_insight/data/test_insight_score.pkl')
    df_test = addUserInfo(df_test)

    # train_insight_path = train_path.replace('train', 'train_insight_score')
    # valid_insight_path = valid_path.replace('valid', 'valid_insight')
    # test_insight_path = test_path.replace('test', 'test_insight_score')
   

    # 保存最终的DataFrame为pickle文件
    with open(train_save_path, 'wb') as f:
        pickle.dump(df_train, f)

    with open(val_save_path, 'wb') as f:
        pickle.dump(df_valid, f)

    with open(test_save_path, 'wb') as f:
        pickle.dump(df_test, f)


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


    