import os
import random
import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score


def set_seed(seed=42):
    """Set random seeds across Python, NumPy, and PyTorch for exact
    reproducibility."""
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def train_one_epoch(model, train_data, optimizer, criterion):
    """Train the model for a single epoch using both structural and content
    channels."""
    model.train()
    optimizer.zero_grad()

    # Pass both structural and content graph channels to the encoder
    z = model.encode(
        train_data.x, train_data.edge_index, train_data.edge_index_content
    )
    out = model.decode(z, train_data.edge_label_index)

    loss = criterion(out, train_data.edge_label)
    loss.backward()
    optimizer.step()
    return loss.item()


@torch.no_grad()
def evaluate(model, eval_data):
    """Evaluate model performance using ROC-AUC and Average Precision (AP)

    metrics.
    """
    model.eval()
    # Forward pass through both channels during evaluation
    z = model.encode(
        eval_data.x, eval_data.edge_index, eval_data.edge_index_content
    )
    out = model.decode(z, eval_data.edge_label_index).sigmoid()

    y_true = eval_data.edge_label.cpu().numpy()
    y_pred = out.cpu().numpy()

    auc = roc_auc_score(y_true, y_pred)
    ap = average_precision_score(y_true, y_pred)
    return auc, ap


def run_multi_seed_experiments(
    get_data_fn, model_class, seeds=[42, 43, 44, 45, 46], epochs=100, lr=0.01
):
    """Run model training and evaluation across multiple random seeds, and

    compute the mean and standard deviation of evaluation metrics.

    :param get_data_fn: Callable that accepts a seed and returns (train_data,
    val_data, test_data).
    :param model_class: The model class to instantiate for each run.
    :param seeds: List of random seeds for reproducibility testing.
    :param epochs: Number of training epochs per seed.
    :param lr: Learning rate for the optimizer.
    """
    results = []

    print(f"🚀 Starting Multi-Seed Evaluation on Seeds: {seeds}\n" + "-" * 50)

    for seed in seeds:
        set_seed(seed)

        # Retrieve dataset splits generated based on the current seed
        train_data, val_data, test_data = get_data_fn(seed)

        # Initialize fresh model, optimizer, and loss function per seed
        model = model_class()
        optimizer = torch.optim.Adam(
            model.parameters(), lr=lr, weight_decay=1e-4
        )
        criterion = torch.nn.BCEWithLogitsLoss()

        # Training loop
        for epoch in range(1, epochs + 1):
            loss = train_one_epoch(model, train_data, optimizer, criterion)

        # Evaluate model on the test set
        test_auc, test_ap = evaluate(model, test_data)
        results.append(
            {"seed": seed, "test_auc": test_auc, "test_ap": test_ap}
        )

        print(
            f"Seed {seed:02d} | Final Loss: {loss:.4f} | Test AUC: {test_auc:.4f} | Test AP: {test_ap:.4f}"
        )

    # Compute final mean and standard deviation metrics
    aucs = [r["test_auc"] for r in results]
    aps = [r["test_ap"] for r in results]

    auc_mean, auc_std = np.mean(aucs), np.std(aucs)
    ap_mean, ap_std = np.mean(aps), np.std(aps)

    print("-" * 50)
    print("📊 Final Multi-Seed Results:")
    print(f"Mean Test AUC : {auc_mean:.4f} ± {auc_std:.4f}")
    print(f"Mean Test AP  : {ap_mean:.4f} ± {ap_std:.4f}")
    print("-" * 50)

    return results