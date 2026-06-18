from data_loader import load_data
from sentiment_analysis import add_sentiment_column
from graph_builder import build_graph
from feature_engineering import build_link_dataset
from model import train_link_prediction_model,predict_link # new import
def main():

    # Load Data
    df = load_data("data/raw_data.csv")

    # Add Sentiment
    df = add_sentiment_column(df)

    # Build Graph
    G = build_graph(df)


    print("Nodes:", G.number_of_nodes())
    print("Edges:", G.number_of_edges())
    

    # Build Link Dataset
    X,y = build_link_dataset(G, df)
    

    # train and evaluation of model 
    model, X_test, y_test = train_link_prediction_model(X, y)
    
    print("\n successfully executed")
    
    

if __name__ == "__main__":
    main()
