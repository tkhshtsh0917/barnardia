"""Train and evaluate ranking heads on cached, locally encoded query windows."""

import json
import time
from dataclasses import asdict

import torch

from barnardia.bench.metrics import means, paired_interval, query_metrics
from barnardia.train.distillation import read_teacher, teacher_distribution
from barnardia.train.encoders.embedding.formats import HEAD_FORMAT_VERSION, feature_recipe
from barnardia.train.objectives import default_set_size

from .fit import baseline, fit, predict

RECIPES = (("listwise", False), ("listwise", True), ("setwise", False), ("setwise", True))


def read_split(root, name):
    data = torch.load(root / f"{name}.pt", map_location="cpu", weights_only=True)
    queries, docs, labels = (data[key].float() for key in ("query", "docs", "labels"))
    if docs.ndim != 3 or docs.shape[1] < 3 or queries.shape != docs.shape[::2]:
        raise ValueError(f"invalid encoder tensor shapes in {name}")
    if labels.shape != docs.shape[:2] or not ((labels == 0) | (labels == 1)).all():
        raise ValueError(f"{name} requires complete binary judgments")
    if not (labels.sum(dim=1) > 0).all() or len(labels) == 0:
        raise ValueError(f"{name} requires nonempty windows with positive gain")
    if not torch.isfinite(queries).all() or not torch.isfinite(docs).all():
        raise ValueError(f"invalid embeddings in {name}")
    return queries, docs, labels


def run(args):
    torch.set_num_threads(4)
    started = time.monotonic()
    manifest = json.loads((args.features / "metadata.json").read_text())
    recipe = feature_recipe(manifest)
    train, valid, test = (read_split(args.features, name) for name in ("train", "validation", "test"))
    set_size = default_set_size(train[2].shape[1])
    cosine = baseline(test, cosine=True)
    report = dict(
        counts=[len(split[-1]) for split in (train, valid, test)],
        retrieval_order=means(baseline(test, cosine=False)),
        cosine=means(cosine),
        validation_cosine=means(baseline(valid, cosine=True)),
        seeds=args.seeds,
        epochs=args.epochs,
        lr=args.lr,
        set_size=set_size,
        runs=[],
    )
    modes = {"supervised": None}
    if args.teacher:
        modes["distilled"] = teacher_distribution(read_teacher(args.features, args.teacher, "train"))
        teacher_metrics = {
            split: query_metrics(read_teacher(args.features, args.teacher, split), data[2])
            for split, data in (("validation", valid), ("test", test))
        }
        report["teacher"] = {split: means(metrics) for split, metrics in teacher_metrics.items()}
        report["teacher_ndcg10_delta_vs_cosine"] = paired_interval(
            teacher_metrics["test"]["ndcg10"], cosine["ndcg10"]
        )
        report["teacher_weight"] = args.teacher_weight

    args.output.mkdir(parents=True, exist_ok=False)
    supervised = {}
    for mode, teacher in modes.items():
        for objective, contextual in RECIPES:
            for seed in args.seeds:
                model, best = fit(train, valid, objective, contextual, args, seed, teacher, set_size=set_size)
                scores = predict(model, test, best["residual_weight"])
                metrics = query_metrics(scores, test[2])
                name = f"{objective}-{'attention' if contextual else 'independent'}-{seed}"
                checkpoint = dict(
                    best,
                    contextual=contextual,
                    embedding_size=train[0].shape[-1],
                    format_version=HEAD_FORMAT_VERSION,
                    encoder_config=asdict(recipe),
                    max_length=recipe.max_length,
                    pooling=recipe.pooling,
                )
                if "encoder_sha256" in manifest:
                    checkpoint["encoder_sha256"] = manifest["encoder_sha256"]

                filename = name if mode == "supervised" else f"distilled-{name}"
                torch.save(checkpoint, args.output / f"{filename}.pt")
                run = dict(
                    name=filename,
                    mode=mode,
                    epoch=best["epoch"],
                    weight=best["residual_weight"],
                    validation=best["validation"],
                    test=means(metrics),
                    ndcg10_delta_vs_cosine=paired_interval(metrics["ndcg10"], cosine["ndcg10"]),
                )
                if mode == "supervised":
                    supervised[name] = metrics["ndcg10"]
                else:
                    run["ndcg10_delta_vs_supervised"] = paired_interval(metrics["ndcg10"], supervised[name])
                report["runs"].append(run)
                print(json.dumps(run), flush=True)
    report["seconds"] = time.monotonic() - started
    (args.output / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
