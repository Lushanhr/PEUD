import torch.utils.data
import pandas as pd


def custom_collate_fn(batch):
    visual_feature_embedding, textual_feature_embedding,  prac_feature_embedding, intere_feature_embedding, wonder_feature_embedding, score, user_info, label= zip(*batch)

    score = list(score)
    score = torch.tensor(score, dtype=torch.float32).unsqueeze(0) if len(score) == 3 else torch.tensor(score, dtype=torch.float32)

    user_info = list(user_info)
    user_info = torch.tensor(user_info, dtype=torch.float32).unsqueeze(0) if len(user_info) == 3 else torch.tensor(user_info, dtype=torch.float32)    

    return torch.tensor(visual_feature_embedding, dtype=torch.float), torch.tensor(textual_feature_embedding,
                                                                                   dtype=torch.float), \
        torch.tensor(prac_feature_embedding, dtype=torch.float), torch.tensor(intere_feature_embedding, dtype=torch.float),  torch.tensor(wonder_feature_embedding, dtype=torch.float), score, user_info, torch.tensor(label, dtype=torch.float).unsqueeze(1)


class MyData(torch.utils.data.Dataset):

    def __init__(self, path):
        super().__init__()

        self.path = path

        self.dataframe = pd.read_pickle(path)

        self.visual_feature_embedding_list = self.dataframe['visual_feature_embedding_cls'].tolist()

        self.textual_feature_embedding_list = self.dataframe['textual_feature_embedding'].tolist()

        self.prac_feature_embedding_list = self.dataframe['practical_feature_embedding'].tolist()

        self.intere_feature_embedding_list = self.dataframe['interesting_feature_embedding'].tolist()

        self.wonder_feature_embedding_list = self.dataframe['wonder_feature_embedding'].tolist()

        self.score_list = self.dataframe['rates'].tolist()

        self.user_info_list = self.dataframe['user_info'].tolist()

        self.label_list = self.dataframe['label'].tolist()

    def __getitem__(self, index):
        visual_feature_embedding = self.visual_feature_embedding_list[index]

        textual_feature_embedding = self.textual_feature_embedding_list[index]
        
        prac_feature_embedding = self.prac_feature_embedding_list[index]
        intere_feature_embedding = self.intere_feature_embedding_list[index]
        wonder_feature_embedding = self.wonder_feature_embedding_list[index]

        score = self.score_list[index]

        user_info = self.user_info_list[index]

        label = self.label_list[index]

        # ====== 关键：展平 user_info ======
        flattened_user_info = []
        for item in user_info:
            if isinstance(item, (list, tuple)):
                # 如果是 embedding 列表，逐个转 float 加入
                flattened_user_info.extend([float(x) for x in item])
            else:
                # 否则直接转 float
                flattened_user_info.append(float(item))
        user_info = flattened_user_info
        # ================================

        return visual_feature_embedding, textual_feature_embedding, prac_feature_embedding, intere_feature_embedding, wonder_feature_embedding, score, user_info, label

    def __len__(self):
        return len(self.dataframe)

