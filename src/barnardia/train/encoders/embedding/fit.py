"""Fit a residual ranking head and select its checkpoint on validation queries."""

import torch
from torch.nn.functional import kl_div, log_softmax, softmax

from barnardia.bench.metrics import means, query_metrics
from barnardia.train.objectives import listwise_loss, setwise_loss

from .head import RankingHead

SET_SIZE = 3


def baseline(split, cosine):
    queries, docs, labels = split
    scores = torch.einsum("bd,bnd->bn", queries, docs) if cosine else torch.zeros_like(labels)
    return query_metrics(scores, labels)


@torch.inference_mode()
def predict(model, split, weight):
    queries, docs, _ = split
    return torch.cat([model(q, d, weight) for q, d in zip(queries.split(32), docs.split(32), strict=True)])


def fit(train, valid, objective, contextual, args, seed, teacher=None):
    torch.manual_seed(seed)
    model = RankingHead(train[0].shape[-1], contextual=contextual)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    best = None
    for epoch in range(1, args.epochs + 1):
        model.train()
        for indices in torch.randperm(len(train[0])).split(16):
            q, docs, labels = (tensor[indices] for tensor in train)
            scores = model(q, docs)
            loss = (
                listwise_loss(scores, labels)
                if objective == "listwise"
                else setwise_loss(scores, labels, SET_SIZE)
            )
            prior = 20 * torch.einsum("bd,bnd->bn", q, docs)
            log_distribution = log_softmax(scores, dim=1)
            loss = loss + 0.25 * kl_div(log_distribution, softmax(prior, dim=1), reduction="batchmean")
            if teacher is not None:
                loss = loss + args.teacher_weight * kl_div(
                    log_distribution, teacher[indices], reduction="batchmean"
                )
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        model.eval()
        for weight in (0.25, 0.5, 1.0):
            scores = predict(model, valid, weight)
            metric = means(query_metrics(scores, valid[2]))
            if best is None or metric["ndcg10"] > best["validation"]["ndcg10"]:
                best = dict(
                    state_dict={key: value.detach().clone() for key, value in model.state_dict().items()},
                    epoch=epoch,
                    residual_weight=weight,
                    validation=metric,
                )
    model.load_state_dict(best["state_dict"])
    return model, best
