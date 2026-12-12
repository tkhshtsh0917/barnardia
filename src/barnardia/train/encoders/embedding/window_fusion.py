"""Train a residual fusion head using frozen full-window and independent scores."""

import torch

from barnardia.bench.metrics import means, query_metrics
from barnardia.train.distillation import teacher_distribution
from barnardia.train.objectives import listwise_loss


def features(full_window, independent):
    if full_window.shape != independent.shape or full_window.ndim != 2 or full_window.shape[1] < 2:
        raise ValueError("expected scores of identical shape [queries, candidates]")

    def standardize(scores):
        return (scores - scores.mean(-1, keepdim=True)) / scores.std(-1, keepdim=True).clamp_min(1e-4)

    full, pointwise = standardize(full_window), standardize(independent)
    return torch.stack([full, pointwise, full * pointwise], dim=-1)


def fit_fusion(train, validation, labels, val_labels, teacher=None):
    head = torch.nn.Linear(3, 1, bias=False)
    with torch.no_grad():
        head.weight.copy_(torch.tensor([[1.0, 0.0, 0.0]]))
    optimizer = torch.optim.AdamW(head.parameters(), lr=0.03)
    best = None
    teacher_targets = None if teacher is None else teacher_distribution(teacher)
    for epoch in range(1, 31):
        scores = head(train).squeeze(-1)
        loss = listwise_loss(scores, labels)
        if teacher_targets is not None:
            loss += torch.nn.functional.kl_div(scores.log_softmax(-1), teacher_targets, reduction="batchmean")
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        with torch.no_grad():
            ndcg = means(query_metrics(head(validation).squeeze(-1), val_labels))["ndcg10"]
            if best is None or ndcg > best["ndcg10"]:
                best = {"epoch": epoch, "ndcg10": ndcg, "weights": head.weight.flatten().tolist()}
    return best
