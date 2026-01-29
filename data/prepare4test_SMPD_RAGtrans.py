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
import logging

# 关闭 Towhee 的 INFO 日志
logging.getLogger("towhee.engine").setLevel(logging.WARNING)
# 如果还有其他 towhee 子模块也打日志，可以统一关掉
logging.getLogger("towhee").setLevel(logging.WARNING)


train_path = "/data/Lushanhr/popularity/MMRA/baselines/CBAN_with_insight/data/SMPD_train_insight_score.pkl"
valid_path = '/data/Lushanhr/popularity/MMRA/baselines/CBAN_with_insight/data/SMPD_val_insight_score.pkl'
test_path = '/data/Lushanhr/popularity/MMRA/baselines/CBAN_with_insight/data/SMPD_test_insight_score.pkl'

train_save_path = "/data/Lushanhr/popularity/MMRA/baselines/CBAN_with_insight/data/SMPD_train_RAGtrans.pkl"
test_save_path = "/data/Lushanhr/popularity/MMRA/baselines/CBAN_with_insight/data/SMPD_test_RAGtrans.pkl"
valid_save_path = "/data/Lushanhr/popularity/MMRA/baselines/CBAN_with_insight/data/SMPD_valid_RAGtrans.pkl"


train_tmp_path = "/data/Lushanhr/popularity/MMRA/baselines/CBAN_with_insight/data/SMPD_train_RAGtrans_tmp.pkl"
test_tmp_path = "/data/Lushanhr/popularity/MMRA/baselines/CBAN_with_insight/data/SMPD_test_RAGtrans_tmp.pkl"
valid_tmp_path = "/data/Lushanhr/popularity/MMRA/baselines/CBAN_with_insight/data/SMPD_valid_RAGtrans_tmp.pkl"

# model = SentenceTransformer('all-MiniLM-L6-v2').cuda()
# embedding_pipeline = AutoPipes.pipeline('towhee/image-embedding-resnet50')
model = None
embedding_pipeline = None



def text_embedding(text):
    # 处理单个文本（str 或 非 str）
    if isinstance(text, str):
        clean_text = text
    elif pd.isna(text):  # 包括 np.nan, None, float('nan') 等
        clean_text = ""
    else:
        # 如果是数字、float、或其他类型，转为字符串（可选）
        clean_text = str(text) if text is not None else ""

    # 如果你有时传入的是列表（比如一批文本），也可以扩展支持：
    # 但根据你的错误堆栈，目前应该是单条调用，所以上面已足够

    title_embedding = model.encode(clean_text, show_progress_bar=False)
    return title_embedding

def img_embedding(img_path):

    
    embedding = embedding_pipeline(img_path)

    return embedding.get()


def textual_feature_extraction(df):

    practical_feature_list = []

    for index, row in tqdm(df.iterrows(), total=len(df), desc='Textual Feature Extraction'):
        text = row['practicial_insight']
        textual_feature = text_embedding(text)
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

    print(df.columns)

    visual_feature_list = []

    img_base_path = "/data/Lushanhr/popularity/data/data_smp"

    for index, row in tqdm(df.iterrows(), total=len(df), desc='Image Feature Extraction'):
        img_path = os.path.join(img_base_path, f"{row['img_path']}")
        img_embedding_feature = img_embedding(img_path)
        visual_feature_list.append(img_embedding_feature)

    df['visual_feature_embedding_cls'] = visual_feature_list

    return df

def addInsightAndRate(df_path):
    insight_folder_path = '/data/Lushanhr/popularity/social_simulator/SMPD/no_social_insights'

    meta_data = pd.read_pickle(df_path)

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
        





def addUserInfo(df_path, target_encoding_dict, oral_paths):
    BLANK = 0

    df = pd.read_pickle(df_path)
    df['img_path'] = oral_paths
    print(df.columns)
    # 第一行
    print(df.iloc[0])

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
            
        # photo_firstdate = (current_timestamp - photo_firstdate) / (24 * 3600)
        # photo_firstdate = np.log1p(max(0, photo_firstdate))  # 避免负值，再 log

        timezone_timezone_id = float(row['timezone_timezone_id'])

        category = target_encoding_dict[path]['category_ts']
        concept = target_encoding_dict[path]['concept_ts']

        totalViews = np.log1p(max(0, float(row['totalViews']))) / 10.0
        totalTags = np.log1p(max(0, float(row['totalTags']))) / 10.0
        totalGeotagged = np.log1p(max(0, float(row['totalGeotagged']))) / 10.0
        totalFaves = np.log1p(max(0, float(row['totalFaves']))) / 10.0
        totalInGroup = np.log1p(max(0, float(row['totalInGroup']))) / 10.0
        photoCount = np.log1p(max(0, float(row['photoCount']))) / 10.0
        followerCount = np.log1p(max(0, float(row['followerCount']))) / 10.0
        followingCount = np.log1p(max(0, float(row['followingCount']))) / 10.0
        category = np.log1p(max(0, category)) / 10.0
        concept = np.log1p(max(0, concept)) / 10.0
        
        category = np.clip(category, 0, 1)
        concept = np.clip(concept, 0, 1)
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
            ispro, canbuypro, timezone_timezone_id, totalViews, totalTags, totalGeotagged, totalFaves, totalInGroup, photoCount, followerCount, followingCount, category, concept
        ]

        
    print(f"User NUll: {user_null}")
    print(f"Location NUll: {location_null}")
    print(BLANK)

    # ---- 为 df 每一行构建 user_info ----
    def make_user_info(item_id):
        return path2user[item_id]

    df['user_info'] = df['img_path'].apply(make_user_info)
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

def target_encoding():
    csv_path = "/data/Lushanhr/popularity/data/data_smp/all_data.csv"
    df = pd.read_csv(csv_path)

    cols_to_keep = [
        'img_file', 'Category', 'Concept', 'label',
        # 其他你模型需要的字段（如 user_info, visual/text features 等）
    ]
    df = df[cols_to_keep].copy()

    GLOBAL_MEAN = df['label'].mean()
    SMOOTHING = 10  # 平滑因子，类别样本少时向全局均值收缩

    # --- Category ---
    cat_stats = df.groupby('Category')['label'].agg(['mean', 'count']).reset_index()
    cat_stats['category_ts'] = (
        (cat_stats['mean'] * cat_stats['count'] + SMOOTHING * GLOBAL_MEAN) /
        (cat_stats['count'] + SMOOTHING)
    )
    category_ts_map = dict(zip(cat_stats['Category'], cat_stats['category_ts']))

    # --- Concept ---
    concept_stats = df.groupby('Concept')['label'].agg(['mean', 'count']).reset_index()
    concept_stats['concept_ts'] = (
        (concept_stats['mean'] * concept_stats['count'] + SMOOTHING * GLOBAL_MEAN) /
        (concept_stats['count'] + SMOOTHING)
    )
    concept_ts_map = dict(zip(concept_stats['Concept'], concept_stats['concept_ts']))

    # 5. 应用映射到整个数据集（包括 val/test）
    df['category_ts'] = df['Category'].map(category_ts_map).fillna(GLOBAL_MEAN)
    df['concept_ts'] = df['Concept'].map(concept_ts_map).fillna(GLOBAL_MEAN)
    
    path2dict = {}
    for _, row in df.iterrows():
        path = row['img_file']
        path2dict[path] = {
            'category_ts': row['category_ts'],
            'concept_ts': row['concept_ts']
        }

    return path2dict


    # print("✅ Target Statistic 特征已生成！")
    # print(f"category_ts 示例: {df['category_ts'].iloc[0]:.4f}")
    # print(f"concept_ts 示例: {df['concept_ts'].iloc[0]:.4f}")
    

if __name__ == '__main__':

    # df_train = addUserInfo(train_path)
    # df_train.to_pickle(train_save_path)
    # df_train = replaceImageEmbedding(train_save_path)
    # df_train.to_pickle(train_save_path)
    # df_train = replaceTextEmbedding(train_save_path)
    # df_train.to_pickle(train_save_path)
    # df_train = addInsightAndRate(train_save_path)
    # df_train.to_pickle(train_save_path)
    # df_train = delOtherFeatures(train_save_path)
    # df_train.to_pickle(train_save_path)

    # df_valid = addUserInfo(valid_path)
    # df_valid.to_pickle(valid_save_path)
    # df_valid = replaceImageEmbedding(valid_save_path)
    # df_valid.to_pickle(valid_save_path)
    # df_valid = replaceTextEmbedding(valid_save_path)
    # df_valid.to_pickle(valid_save_path)
    # df_valid = addInsightAndRate(valid_save_path)
    # df_valid.to_pickle(valid_save_path)
    # df_valid = delOtherFeatures(valid_save_path)
    # df_valid.to_pickle(valid_save_path)


    # df_test = addUserInfo(test_path)
    # df_test.to_pickle(test_save_path)
    # df_test = replaceImageEmbedding(test_save_path)
    # df_test.to_pickle(test_save_path)
    # df_test = replaceTextEmbedding(test_save_path)
    # df_test.to_pickle(test_save_path)
    # df_test = addInsightAndRate(test_save_path)
    # df_test.to_pickle(test_save_path)
    # df_test = delOtherFeatures(test_save_path)
    # df_test.to_pickle(test_save_path)   

    oral_train = pd.read_pickle(train_path)
    oral_train_path = oral_train['img_path']
    oral_valid = pd.read_pickle(valid_path)
    oral_valid_path = oral_valid['img_path']
    oral_test = pd.read_pickle(test_path)
    oral_test_path = oral_test['img_path']


    del oral_train
    del oral_valid
    del oral_test


    target_encode = target_encoding()
    df_train = addUserInfo(train_save_path, target_encode, oral_train_path)
    df_valid = addUserInfo(valid_save_path, target_encode, oral_valid_path)
    df_test = addUserInfo(test_save_path, target_encode, oral_test_path)
    df_train.to_pickle(train_tmp_path)
    df_valid.to_pickle(valid_tmp_path)
    df_test.to_pickle(test_tmp_path)