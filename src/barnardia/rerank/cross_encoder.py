"""Score text pairs with a preloaded single-logit cross-encoder."""

import torch


@torch.inference_mode()
def score(model, tokenizer, queries, docs, batch_size, max_length, device):
    # Length bucketing reduces padding while preserving the manifest order.
    order = sorted(range(len(docs)), key=lambda i: len(queries[i]) + len(docs[i]))
    scores = torch.empty(len(docs))
    for offset in range(0, len(docs), batch_size):
        ids = order[offset : offset + batch_size]
        encoded = tokenizer(
            [queries[i] for i in ids],
            [docs[i] for i in ids],
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        ).to(device)
        logits = model(**encoded).logits
        if logits.shape != (len(ids), 1) or not logits.isfinite().all():
            raise ValueError("cross-encoder must return one finite score per pair")
        scores[ids] = logits[:, 0].float().cpu()
    return scores
