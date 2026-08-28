import torch
import torch.nn as nn
from torch_geometric.transforms import RandomLinkSplit

import config
from data_loader import prepare_dataset
from model import DualChannelGNNPredictor
from recommender import predict_link_probability, recommend_top_k_friends
from train import evaluate, train_one_epoch


def main():
    print("=" * 60)
    print("Starting Sentiment-Aware GNN Link Prediction Pipeline")
    print("=" * 60)

    # ۱. اماده‌سازی داده‌ها
    data, user_to_idx = prepare_dataset()

    # ۲. تقسیم یال‌ها به مجموعه‌های آموزش/ارزیابی/تست
    transform = RandomLinkSplit(
        num_val=config.VAL_RATIO,
        num_test=config.TEST_RATIO,
        is_undirected=not config.IS_DIRECTED,
        add_negative_train_samples=True,
    )
    train_data, val_data, test_data = transform(data)

    train_data = train_data.to(config.DEVICE)
    val_data = val_data.to(config.DEVICE)
    test_data = test_data.to(config.DEVICE)

    # ۳. تعریف مدل، به‌ینه‌ساز و تابع زیان
    model = DualChannelGNNPredictor(
        in_channels=len(config.TOPICS),
        hidden_channels=config.HIDDEN_CHANNELS,
        out_channels=config.OUT_CHANNELS,
    ).to(config.DEVICE)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=config.LEARNING_RATE,
        weight_decay=config.WEIGHT_DECAY,
    )
    criterion = nn.BCEWithLogitsLoss()

    # ۴. اجرای حلقه آموزش
    print("\nTraining Model...")
    for epoch in range(1, config.EPOCHS + 1):
        loss = train_one_epoch(model, train_data, optimizer, criterion)
        if epoch % 20 == 0 or epoch == 1:
            val_auc, val_ap = evaluate(model, val_data)
            print(
                f"Epoch: {epoch:03d} | Loss: {loss:.4f} | Val AUC: {val_auc:.4f} | Val AP: {val_ap:.4f}"
            )

    # ۵. ارزیابی نهایی
    test_auc, test_ap = evaluate(model, test_data)
    print("\n" + "=" * 60)
    print(f"🎯 Final Test Results -> AUC-ROC: {test_auc:.4f} | AP: {test_ap:.4f}")
    print("=" * 60)

    # ---------------------------------------------------------
    # 6. Inference & Recommendations (استفاده از فایل جدید)
    # ---------------------------------------------------------
    # ۱. تست احتمال لینک بین دو کاربر خاص
    predict_link_probability(
        "U0017", "U0042", model, data, user_to_idx, config.DEVICE
    )

    # ۲. پیشنهاد ۵ دوست جدید برای کاربر U0017
    recommend_top_k_friends(
        "U0017", model, data, user_to_idx, config.DEVICE, k=5
    )


if __name__ == "__main__":
    main()