import pickle
import pandas as pd

path = "SMPD_train_insight_score.pkl"
data = pd.read_pickle(path)

data = data [:1000] 


data.to_pickle("SMPD_train_insight_score_demo.pkl")