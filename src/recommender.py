import torch


@torch.no_grad()
def predict_link_probability(
    user_id1, user_id2, model, data, user_to_idx, device
):
    """Calculate link probability between two target users in percentage."""
    model.eval()

    if user_id1 not in user_to_idx or user_id2 not in user_to_idx:
        print(f"❌ User ID {user_id1} or {user_id2} not found in dataset.")
        return None

    idx1 = user_to_idx[user_id1]
    idx2 = user_to_idx[user_id2]

    x = data.x.to(device)
    edge_index_struct = data.edge_index.to(device)
    edge_index_content = data.edge_index_content.to(device)

    z = model.encode(x, edge_index_struct, edge_index_content)
    edge_label_index = torch.tensor([[idx1], [idx2]], dtype=torch.long).to(
        device
    )

    logit = model.decode(z, edge_label_index)
    probability = torch.sigmoid(logit).item()
    percentage = probability * 100

    print("\n" + "─" * 50)
    print("🔮 Link Prediction")
    print(f"   • Source User (User A): {user_id1}")
    print(f"   • Target User (User B): {user_id2}")
    print(f"   • Link Probability   : {percentage:.2f}%")
    print("─" * 50)

    return percentage


@torch.no_grad()
def recommend_top_k_friends(
    target_user_id,
    model,
    data,
    user_to_idx,
    device,
    k=5,
    exclude_existing=True,
):
    """Find Top-K users with highest link probability for a target user (Friend Recommendation System)."""
    model.eval()

    if target_user_id not in user_to_idx:
        print(f"❌ User {target_user_id} not found in dataset.")
        return

    target_idx = user_to_idx[target_user_id]
    idx_to_user = {idx: uid for uid, idx in user_to_idx.items()}

    x = data.x.to(device)
    edge_index_struct = data.edge_index.to(device)
    edge_index_content = data.edge_index_content.to(device)

    z = model.encode(x, edge_index_struct, edge_index_content)

    existing_friends = set()
    if exclude_existing:
        src_nodes = data.edge_index[0].cpu().numpy()
        dst_nodes = data.edge_index[1].cpu().numpy()
        for src, dst in zip(src_nodes, dst_nodes):
            if src == target_idx:
                existing_friends.add(dst)

    candidate_indices = [
        idx
        for idx in range(len(user_to_idx))
        if idx != target_idx and idx not in existing_friends
    ]

    if not candidate_indices:
        print("No new candidates found for recommendation.")
        return

    candidate_tensor = torch.tensor(candidate_indices, dtype=torch.long).to(
        device
    )
    target_tensor = (
        torch.tensor([target_idx] * len(candidate_indices), dtype=torch.long)
        .to(device)
    )

    edge_label_index = torch.stack([target_tensor, candidate_tensor], dim=0)
    logits = model.decode(z, edge_label_index)
    probs = torch.sigmoid(logits).cpu().numpy()

    top_k_indices = probs.argsort()[::-1][:k]

    print("\n" + "=" * 60)
    print(
        f"🌟 Top-{k} Friend Recommendations for User {target_user_id}:"
    )
    print("=" * 60)

    for rank, idx_in_top in enumerate(top_k_indices, start=1):
        cand_idx = candidate_indices[idx_in_top]
        cand_user_id = idx_to_user[cand_idx]
        prob_percent = probs[idx_in_top] * 100
        print(
            f"  {rank}. User: {cand_user_id:<8} | Link Probability: {prob_percent:.2f}%"
        )

    print("=" * 60)