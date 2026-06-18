from textblob import TextBlob

def get_sentiment(text):
    analysis = TextBlob(text)
    return analysis.sentiment.polarity

def add_sentiment_column(df):
    df["sentiment"] = df["text"].apply(get_sentiment)
    return df
