import networkx as nx

def build_graph(df):
    G = nx.Graph()

    for _, row in df.iterrows():
        user = row["user"]
        target = row["target"]
        sentiment = row["sentiment"]

        G.add_edge(user, target, sentiment=sentiment)

    return G
