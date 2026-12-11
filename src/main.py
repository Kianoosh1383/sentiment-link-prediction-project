import torch
import torch.nn as nn
from torch_geometric.transforms import RandomLinkSplit

import config
from data_loader import prepare_dataset

# Import proposed model and baseline architectures
from model import (
    DualChannelGNNPredictor,
    SingleGATPredictor,
    SingleGCNPredictor,
)
from recommender import predict_link_probability, recommend_top_k_friends
from train import run_multi_seed_experiments, set_seed, train_one_epoch


def build_data_generator(data):
    """Creates a closure that generates fresh dataset splits deterministically

    based on the input random seed.
    """

    def get_data_splits(seed):
        # Set seed for reproducible graph edge splitting
        set_seed(seed)

        transform = RandomLinkSplit(
            num_val=config.VAL_RATIO,
            num_test=config.TEST_RATIO,
            is_undirected=not config.IS_DIRECTED,
            add_negative_train_samples=True,
        )
        train_data, val_data, test_data = transform(data)

        return (
            train_data.to(config.DEVICE),
            val_data.to(config.DEVICE),
            test_data.to(config.DEVICE),
        )

    return get_data_splits


def build_model_factory(model_class):
    """Factory closure to instantiate any target GNN architecture using project

    configuration parameters.
    """

    def create_model():
        return model_class(
            in_channels=len(config.TOPICS),
            hidden_channels=config.HIDDEN_CHANNELS,
            out_channels=config.OUT_CHANNELS,
        ).to(config.DEVICE)

    return create_model


def main():
    print("=" * 60)
    print("Starting Sentiment-Aware GNN Multi-Seed Evaluation Pipeline")
    print("=" * 60)

    # 1. Load initial dataset
    data, user_to_idx = prepare_dataset()
    get_data_fn = build_data_generator(data)
    seeds = [42, 43, 44, 45, 46]

    # 2. Define candidate models for baseline comparison
    models_to_test = {
        "Proposed Dual-Channel GNN": DualChannelGNNPredictor,
        "Single GAT Baseline": SingleGATPredictor,
        "Single GCN Baseline": SingleGCNPredictor,
    }

    # 3. Execute multi-seed evaluation across all architectures
    all_results = {}
    for model_name, model_cls in models_to_test.items():
        print("\n" + "=" * 60)
        print(f"Running Experiments for: {model_name}")
        print("=" * 60)

        model_factory = build_model_factory(model_cls)
        results = run_multi_seed_experiments(
            get_data_fn=get_data_fn,
            model_class=model_factory,
            seeds=seeds,
            epochs=config.EPOCHS,
            lr=config.LEARNING_RATE,
        )
        all_results[model_name] = results

    # ---------------------------------------------------------
    # 4. Inference & Recommendations (using final proposed model)
    # ---------------------------------------------------------
    print("\n" + "=" * 60)
    print("Running Inference & Recommendations (Proposed Model)...")
    print("=" * 60)

    proposed_factory = build_model_factory(DualChannelGNNPredictor)

    set_seed(42)
    train_data, val_data, test_data = get_data_fn(42)
    final_model = proposed_factory()
    optimizer = torch.optim.Adam(
        final_model.parameters(),
        lr=config.LEARNING_RATE,
        weight_decay=config.WEIGHT_DECAY,
    )
    criterion = nn.BCEWithLogitsLoss()

    for epoch in range(1, config.EPOCHS + 1):
        train_one_epoch(final_model, train_data, optimizer, criterion)

    # Predict link probability between two target users
    predict_link_probability(
        "U0017", "U0042", final_model, data, user_to_idx, config.DEVICE
    )

    # Recommend top-5 new friends for user U0017
    recommend_top_k_friends(
        "U0017", final_model, data, user_to_idx, config.DEVICE, k=5
    )


if __name__ == "__main__":
    main()