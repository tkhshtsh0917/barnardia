"""Optimize a single-logit cross-encoder on judged candidate windows."""

import time

import torch
from torch.nn.functional import kl_div, log_softmax

from barnardia.bench.metrics import means, query_metrics
from barnardia.train.objectives import listwise_loss, setwise_loss
from barnardia.train.ranking import swap_loss

from .checkpoint import load_training_model


def pair_batches(split, tokenizer, max_length):
    queries, docs, labels = split
    encoded = tokenizer(queries, docs, truncation=True, max_length=max_length)
    return [{key: values[i] for key, values in encoded.items()} for i in range(labels.numel())]


def forward(model, tokenizer, encoded, indices, width):
    examples = [encoded[i] for q in indices for i in range(q * width, (q + 1) * width)]
    inputs = tokenizer.pad(examples, padding=True, return_tensors="pt")
    logits = model(**inputs).logits
    if logits.shape != (len(examples), 1):
        raise ValueError("expected one logit per pair")
    return logits.reshape(len(indices), width)


def objective_loss(scores, labels, objective, teacher=None, teacher_weight=1.0, *, set_size=3):
    if objective == "lambdarank":
        loss = swap_loss(scores, labels, cutoff=10).mean()
    elif objective == "listwise":
        loss = listwise_loss(scores, labels)
    elif objective == "setwise":
        loss = setwise_loss(scores, labels, set_size)
    else:
        raise ValueError(f"unknown training objective: {objective}")

    if teacher is not None:
        loss = loss + teacher_weight * kl_div(
            log_softmax(scores.float(), dim=1), teacher, reduction="batchmean"
        )
    return loss


@torch.inference_mode()
def validate(model, tokenizer, valid, batch_size):
    encoded, labels = valid
    model.eval()
    scores = torch.cat(
        [
            forward(model, tokenizer, encoded, indices.tolist(), labels.shape[1])
            for indices in torch.arange(len(labels)).split(batch_size)
        ]
    )
    return means(query_metrics(scores, labels))


def fit(args, tokenizer, train, valid, objective, teacher, seed, directory):
    started = time.monotonic()
    torch.manual_seed(seed)
    model = load_training_model(args.model, args.train_last_layers)
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=args.lr)
    # Older readers expect every parameter except the input embeddings.
    embeddings = set(model.get_input_embeddings().parameters())
    parameters = {name: p for name, p in model.named_parameters() if p not in embeddings}

    encoded, labels = train
    best = None
    for epoch in range(1, args.epochs + 1):
        model.train()
        for indices in torch.randperm(len(labels)).split(args.batch_queries):
            scores = forward(model, tokenizer, encoded, indices.tolist(), labels.shape[1])
            loss = objective_loss(
                scores,
                labels[indices],
                objective,
                None if teacher is None else teacher[indices],
                args.teacher_weight,
                set_size=args.set_size,
            )
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(parameters.values(), 1.0, error_if_nonfinite=True)
            optimizer.step()
        metrics = validate(model, tokenizer, valid, args.batch_queries)
        if best is None or metrics["ndcg10"] > best["validation"]["ndcg10"]:
            best = {"epoch": epoch, "validation": metrics}
            torch.save(
                {name: parameter.detach() for name, parameter in parameters.items()}, directory / "delta.pt"
            )
    return {**best, "seconds": time.monotonic() - started, "seed": seed}
