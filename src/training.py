"""Train a similarity model on STS-B, choosing the best epoch on the dev split.

Usage: python -m src.training --config configs/config.yaml [--model alignment|siamese] [--seed 42]
"""
import argparse
import copy
import json
import math
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from safetensors.torch import load_file, save_file

from models.advanced import AlignmentModel
from models.baseline import SiameseModel
from models.utils import ROOT, PairScorer, get_device, load_config, set_seed
from src.evaluation import score_metrics
from src.preprocessing import load_pairs

Pair = dict[str, Any]


def build_model(config: dict[str, Any], kind: str = "alignment", **overrides: Any) -> PairScorer:
    """Create a model from the configuration; ``overrides`` replace single model options."""
    options = {**config["model"], **overrides}
    if kind == "siamese":
        return SiameseModel(options["encoder"], options["max_length"]).to(get_device())
    names = ("encoder", "max_length", "temperature", "channels", "learned_weights")
    return AlignmentModel(**{name: options[name] for name in names}).to(get_device())


def make_batches(pairs: list[Pair], size: int, rng: random.Random) -> list[list[Pair]]:
    """Shuffle the pairs into batches of similar length, which wastes less padding."""
    shuffled = rng.sample(pairs, len(pairs))
    batches = []
    for start in range(0, len(shuffled), size * 20):
        pool = sorted(shuffled[start:start + size * 20],
                      key=lambda p: max(len(p["words_a"]), len(p["words_b"])))
        batches += [pool[i:i + size] for i in range(0, len(pool), size)]
    rng.shuffle(batches)
    return batches


def train(model: PairScorer, train_pairs: list[Pair], dev_pairs: list[Pair],
          settings: dict[str, Any], seed: int) -> list[dict[str, float]]:
    """Fit the model with a mean squared error loss and keep the best dev epoch.

    Args:
        settings: the ``training`` section of the configuration.

    Returns:
        One record per epoch with the loss, the dev metrics and the duration. The model is left
        with the weights of the epoch that has the highest dev Spearman correlation.
    """
    set_seed(seed)
    rng = random.Random(seed)
    encoder = list(model.words.parameters())
    known = {id(p) for p in encoder}
    head = [p for p in model.parameters() if id(p) not in known and p.requires_grad]
    groups = [{"params": encoder, "lr": settings["learning_rate"]}]
    if head:
        groups.append({"params": head, "lr": settings["head_learning_rate"]})
    optimizer = torch.optim.AdamW(groups, weight_decay=settings["weight_decay"])
    total = settings["epochs"] * math.ceil(len(train_pairs) / settings["batch_size"])
    warmup = max(1, int(settings["warmup_fraction"] * total))

    def rate(step: int) -> float:
        """Linear warm-up followed by linear decay to zero."""
        return min((step + 1) / warmup, max(0.0, (total - step) / max(1, total - warmup)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, rate)
    gold = np.array([p["score"] for p in dev_pairs])
    history, best = [], None
    for epoch in range(1, settings["epochs"] + 1):
        started, losses = time.time(), []
        model.train()
        for batch in make_batches(train_pairs, settings["batch_size"], rng):
            predicted = model(batch)
            target = torch.tensor([p["score"] / 5 for p in batch], dtype=predicted.dtype,
                                  device=predicted.device)
            loss = torch.nn.functional.mse_loss(predicted, target)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            losses.append(loss.detach())
        record = {"epoch": epoch, "loss": float(torch.stack(losses).mean()),
                  **score_metrics(model.predict(dev_pairs), gold),
                  "seconds": round(time.time() - started, 1)}
        history.append(record)
        if best is None or record["spearman"] > best[0]:
            best = (record["spearman"], copy.deepcopy(model.state_dict()))
    model.load_state_dict(best[1])
    return history


def save_model(model: AlignmentModel, folder: Path) -> None:
    """Save an alignment model at half precision, with its options and tokenizer.

    Half precision keeps the file below 50 MB; weights are converted back when loaded.
    """
    folder.mkdir(parents=True, exist_ok=True)
    state = {k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}
    save_file({k: v.half() if v.is_floating_point() else v for k, v in state.items()},
              str(folder / "model.safetensors"))
    model.words.tokenizer.save_pretrained(folder)
    model.words.encoder.config.save_pretrained(folder)
    with open(folder / "options.json", "w", encoding="utf-8") as handle:
        json.dump(model.options, handle, indent=2)


def load_model(folder: Path, device: torch.device | None = None) -> AlignmentModel:
    """Load a model written by ``save_model``; needs no internet connection."""
    if not (folder / "model.safetensors").exists():
        raise FileNotFoundError(f"no model in {folder}: run `python -m src.training` first")
    with open(folder / "options.json", encoding="utf-8") as handle:
        options = json.load(handle)
    model = AlignmentModel(**{**options, "encoder": str(folder)}, pretrained=False)
    model.options = options
    state = load_file(str(folder / "model.safetensors"))
    model.load_state_dict({k: v.float() if v.is_floating_point() else v
                           for k, v in state.items()})
    return model.to(device or get_device()).eval()


def main() -> None:
    """Train one model from the command line and save it."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--model", choices=["alignment", "siamese"], default="alignment")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--output", type=Path, default=ROOT / "checkpoints" / "alignment")
    args = parser.parse_args()
    config = load_config(args.config)
    seed = config["seed"] if args.seed is None else args.seed
    set_seed(seed)
    model = build_model(config, args.model)
    for record in train(model, load_pairs("stsb_train"), load_pairs("stsb_dev"),
                        config["training"], seed):
        print(json.dumps(record), flush=True)
    if args.model == "alignment":
        save_model(model, args.output)
        print(f"saved to {args.output}")


if __name__ == "__main__":
    main()
