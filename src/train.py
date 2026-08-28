import torch
from sklearn.metrics import average_precision_score, roc_auc_score


def train_one_epoch(model, train_data, optimizer, criterion):
    model.train()
    optimizer.zero_grad()

    # ✅ ارسال همزمان هر دو کانال (ساختاری و محتوایی)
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
    model.eval()
    # ✅ ارسال همزمان هر دو کانال در مرحله ارزیابی
    z = model.encode(
        eval_data.x, eval_data.edge_index, eval_data.edge_index_content
    )
    out = model.decode(z, eval_data.edge_label_index).sigmoid()

    y_true = eval_data.edge_label.cpu().numpy()
    y_pred = out.cpu().numpy()

    auc = roc_auc_score(y_true, y_pred)
    ap = average_precision_score(y_true, y_pred)
    return auc, ap