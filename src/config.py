import torch

# مسیرها و موضوعات
CSV_FILE_PATH = "data/twitter_sentiment_link_prediction_5k.csv"
TOPICS = [
    "sports",
    "politics",
    "technology",
    "economy",
    "entertainment",
    "science",
    "health",
    "environment",
]

# تنظیمات گراف
IS_DIRECTED = True
CONTENT_THRESHOLD = 0.75  # آستانه شباهت کسینوسی برای کانال محتوایی

# ابرپارامترهای مدل دوکاناله
HIDDEN_CHANNELS = 32
OUT_CHANNELS = 16
LEARNING_RATE = 0.005
WEIGHT_DECAY = 1e-4
EPOCHS = 100

# تقسیم داده‌ها
VAL_RATIO = 0.1
TEST_RATIO = 0.2

# دستگاه اجرا
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")