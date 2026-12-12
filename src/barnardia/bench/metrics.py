"""Ranking and set metrics on common candidate pools."""

import torch


def query_metrics(scores, labels, set_k=3):
    order = scores.argsort(dim=1, descending=True, stable=True)
    ranked = labels.gather(1, order)
    ideal = labels.sort(dim=1, descending=True).values
    cap = min(10, labels.shape[1])
    discount = torch.arange(2, cap + 2, device=labels.device).float().log2().reciprocal()
    dcg = (ranked[:, :cap] * discount).sum(dim=1)
    idcg = (ideal[:, :cap] * discount).sum(dim=1)
    set_gain = ranked[:, :set_k].sum(dim=1)
    return {
        "ndcg10": dcg / idcg,
        "recall3": set_gain / labels.sum(dim=1),
        "optimal_set3": (set_gain == ideal[:, :set_k].sum(dim=1)).float(),
    }


def means(metrics):
    return {name: float(values.mean()) for name, values in metrics.items()}


def paired_interval(scores, baseline, seed=42):
    delta = scores - baseline
    generator = torch.Generator().manual_seed(seed)
    sample = torch.randint(len(delta), (10000, len(delta)), generator=generator)
    interval = delta[sample].mean(dim=1).quantile(torch.tensor([0.025, 0.975]))
    return [float(delta.mean()), *interval.tolist()]
