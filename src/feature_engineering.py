import networkx as nx
import random
import itertools
from sklearn.utils import shuffle

def compute_user_sentiment(df):
    """
    mohasebeye sentiment yek user

    """
    return df.groupby("user")["sentiment"].mean().to_dict()


def create_features(u, v, G, user_sentiment):
    """
    tolide vijegi baraye do node
    
    """

    sentiment_u = user_sentiment.get(u, 0)
    sentiment_v = user_sentiment.get(v, 0)

    sentiment_diff = abs(sentiment_u - sentiment_v)

    common_neighbors = len(list(nx.common_neighbors(G, u, v)))

    jaccard = list(nx.jaccard_coefficient(G, [(u, v)]))[0][2]

    return [sentiment_diff, common_neighbors, jaccard]




def build_link_dataset(G, df):
    """
    Build balanced dataset for link prediction:
    - All positive samples (existing edges)
    - Random negative samples (non-edges)
    """

    X = []
    y = []

    user_sentiment = compute_user_sentiment(df)

    # ----------------------------------------
    # 1) Positive samples (real edges)
    # ----------------------------------------
    positive_pairs = list(G.edges())

    for u, v in positive_pairs:
        features = create_features(u, v, G, user_sentiment)
        X.append(features)
        y.append(1)

    # ----------------------------------------
    # 2) All possible node pairs = non-edges + edges
    # ----------------------------------------
    nodes = list(G.nodes())
    all_pairs = list(itertools.combinations(nodes, 2))

    # ----------------------------------------
    # 3) Extract negative pairs (pairs without an edge)
    # ----------------------------------------
    negative_pairs = [pair for pair in all_pairs if not G.has_edge(*pair)]

    # تعداد نمونه منفی = تعداد مثبت
    negative_pairs = random.sample(negative_pairs, len(positive_pairs))

    for u, v in negative_pairs:
        features = create_features(u, v, G, user_sentiment)
        X.append(features)
        y.append(0)

    
    return X, y
