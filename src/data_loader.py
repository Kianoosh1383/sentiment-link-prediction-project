import networkx as nx
import nltk
import numpy as np
import pandas as pd
import torch
from nltk.sentiment.vader import SentimentIntensityAnalyzer
from sklearn.metrics.pairwise import cosine_similarity
from torch_geometric.data import Data
from tqdm import tqdm

import config


def prepare_dataset():
    nltk.download("vader_lexicon", quiet=True)

    df = pd.read_csv(config.CSV_FILE_PATH)
    user_ids = sorted(df["user_id"].unique())
    user_to_idx = {uid: idx for idx, uid in enumerate(user_ids)}

    # ۱. استخراج بردار احساسات کاربران
    sia = SentimentIntensityAnalyzer()
    df["sentiment_score"] = [
        sia.polarity_scores(text)["compound"] for text in df["tweet_text"]
    ]

    user_sentiment_vectors = {}
    for uid in tqdm(user_ids, desc="Processing Sentiment Vectors"):
        user_tweets = df[df["user_id"] == uid]
        sentiment_vec = []
        for topic in config.TOPICS:
            topic_tweets = user_tweets[user_tweets["topic"] == topic]
            if len(topic_tweets) > 0:
                sentiment_vec.append(
                    round(float(topic_tweets["sentiment_score"].mean()), 3)
                )
            else:
                sentiment_vec.append(0.0)
        user_sentiment_vectors[uid] = np.array(sentiment_vec)

    # ۲. ساخت کانال اول: یال‌های ساختاری (ریپلای‌ها)
    struct_edges = []
    for _, row in df.iterrows():
        u_id, v_id = row["user_id"], row["reply_to_user_id"]
        if u_id in user_to_idx and v_id in user_to_idx:
            struct_edges.append([user_to_idx[u_id], user_to_idx[v_id]])

    edge_index_struct = (
        torch.tensor(struct_edges, dtype=torch.long).t().contiguous()
    )

    # ۳. ساخت کانال دوم: یال‌های محتوایی (شباهت کسینوسی احساسات)
    sentiment_matrix = np.array(
        [user_sentiment_vectors[uid] for uid in user_ids]
    )
    sim_matrix = cosine_similarity(sentiment_matrix)
    content_adj = (sim_matrix >= config.CONTENT_THRESHOLD).astype(int)
    np.fill_diagonal(content_adj, 0)  # حذف خود-حلقه‌ها

    content_edges = np.array(np.nonzero(content_adj))
    edge_index_content = torch.tensor(content_edges, dtype=torch.long)

    # ۴. ساخت شیء PyTorch Geometric
    x = torch.tensor(sentiment_matrix, dtype=torch.float)

    pyg_data = Data(
        x=x,
        edge_index=edge_index_struct,
        edge_index_content=edge_index_content,
    )

    return pyg_data, user_to_idx