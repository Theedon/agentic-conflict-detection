"""TSRCDF-SS (Wang et al., PLOS ONE 2026), the external baseline, reimplemented in PyTorch.

A trained classifier, not an LLM. Two sentence encoders (SBERT and SimCSE) are fine-tuned on
labelled requirement pairs. Each pair then becomes one feature vector (both sentence vectors and
their difference, from each encoder), and a small feed-forward network labels it.

Written from the paper, because the authors' released main script does not run. Settings marked
[paper] come from its Table 1 and equations, [code] from the released scripts where the paper is
silent, and [ours] where neither says.
"""

from __future__ import annotations

import math
import random
import urllib.request
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from hashlib import md5
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedGroupKFold
from torch import Tensor, nn
from transformers import AutoModel, AutoTokenizer

from conflict_detection import config
from conflict_detection.data import DEV_DOCUMENT, Dataset

NEUTRAL, CONFLICT = 0, 1  # [code]

CN_PATH = config.ROOT / "data" / "external" / "cn.csv"
CN_URL = "https://raw.githubusercontent.com/Mr-Happy00/TSRCDF-SS/6d1df43/data/cn.csv"
CN_MD5 = "60190fa01aed4ddb6d33daf14f8abc91"
HELD_OUT_FOLDS = 10  # one fold in ten of CN is held out [ours]
SPLIT_SEED = 1  # the same split for every training seed [ours]
MIN_CN_MACRO_F1 = 0.95  # the build check; the paper reports 0.993 on CN [ours]

MAX_TOKENS = 128  # [code]

ENCODER_EPOCHS = 10  # [paper]
ENCODER_BATCH = 16  # [paper]
WEIGHT_DECAY = 0.01  # [code], the library default it relies on
MAX_GRAD_NORM = 1.0  # [code], the library default it relies on

CLASSIFIER_EPOCHS = 10  # [code]
CLASSIFIER_BATCH = 32  # [code], the Keras default it relies on
CLASSIFIER_LR = 1e-5  # [paper]
LR_DECAY_STEPS, LR_DECAY_RATE = 10_000, 0.95  # [paper]

ALPHA = 0.4  # [paper]
GAMMA_BASE, ETA = 2.0, 1.0  # [paper]
LAMBDA_CONFIDENCE = 0.1  # [paper]
LAMBDA_CLASS_MIX = 0.1  # [paper]


@dataclass(frozen=True)
class Example:
    text_1: str
    text_2: str
    label: int  # NEUTRAL or CONFLICT


@dataclass(frozen=True)
class EncoderSpec:
    name: str
    model: str
    revision: str
    pooling: str  # "mean": average of the token vectors; "pooler": the model's pooled output
    learning_rate: float
    warmup_steps: Callable[[int], int]  # from the number of training pairs


# SBERT: the checkpoint named by Malik et al. (arXiv 2301.03709), whose SR-BERT this method extends.
SBERT = EncoderSpec(
    "sbert", "sentence-transformers/distilbert-base-nli-mean-tokens", "b404353e5a0ef9cdf6a4500baa81aaec875d4db0",
    pooling="mean", learning_rate=2e-5, warmup_steps=lambda n: 665,
)
# SimCSE: the paper describes the unsupervised variant.
SIMCSE = EncoderSpec(
    "simcse", "princeton-nlp/unsup-simcse-bert-base-uncased", "218baf6bc48c463a53f5b4e1c568299537fab124",
    pooling="pooler", learning_rate=5e-5, warmup_steps=lambda n: int(ENCODER_EPOCHS * n / ENCODER_BATCH * 0.1),
)


# --- Data -----------------------------------------------------------------------------------


def load_cn(path: Path = CN_PATH) -> list[Example]:
    """The CN pairs as released. Downloaded on first use and checked against a fixed checksum."""
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(CN_URL, path)
    if md5(path.read_bytes()).hexdigest() != CN_MD5:
        raise ValueError(f"{path} is not the released CN file")
    labels = {"Conflict": CONFLICT, "Neutral": NEUTRAL}
    df = pd.read_csv(path)
    return [Example(a, b, labels[c]) for a, b, c in zip(df["Text1"], df["Text2"], df["Class"], strict=True)]


def development_examples(dataset: Dataset) -> list[Example]:
    """Every pair of the development document, labelled from the answer key."""
    conflicts = {c.pair for c in dataset.conflicts_in(DEV_DOCUMENT)}
    return [
        Example(a.text, b.text, CONFLICT if frozenset((a.id, b.id)) in conflicts else NEUTRAL)
        for a, b in combinations(dataset.documents[DEV_DOCUMENT].requirements, 2)
    ]


def split_cn(cn: Sequence[Example]) -> tuple[list[Example], list[Example]]:
    """(training, held out). Keeps the class mix, and keeps every copy of a pair, in either order, on one side."""
    labels = [e.label for e in cn]
    groups = [" || ".join(sorted((e.text_1, e.text_2))) for e in cn]
    folds = StratifiedGroupKFold(n_splits=HELD_OUT_FOLDS, shuffle=True, random_state=SPLIT_SEED)
    train, held_out = next(folds.split(np.zeros(len(cn)), labels, groups))
    return [cn[i] for i in train], [cn[i] for i in held_out]


# --- Encoders -------------------------------------------------------------------------------


class Encoder(nn.Module):
    def __init__(self, spec: EncoderSpec):
        super().__init__()
        self.spec = spec
        self.tokenizer = AutoTokenizer.from_pretrained(spec.model, revision=spec.revision)
        self.model = AutoModel.from_pretrained(spec.model, revision=spec.revision)

    def forward(self, texts: Sequence[str]) -> Tensor:
        batch = self.tokenizer(list(texts), return_tensors="pt", padding=True, truncation=True, max_length=MAX_TOKENS)
        batch = batch.to(self.model.device)
        out = self.model(**batch)
        if self.spec.pooling == "pooler":
            return out.pooler_output
        mask = batch["attention_mask"].unsqueeze(-1).to(out.last_hidden_state.dtype)
        return (out.last_hidden_state * mask).sum(1) / mask.sum(1)

    @torch.no_grad()
    def encode(self, texts: Sequence[str], batch_size: int = 64) -> dict[str, Tensor]:
        """One vector per distinct text, with dropout off."""
        self.eval()
        unique = sorted(set(texts), key=lambda t: (len(t), t))
        vectors: dict[str, Tensor] = {}
        for i in range(0, len(unique), batch_size):
            chunk = unique[i : i + batch_size]
            vectors.update(zip(chunk, self(chunk).cpu(), strict=True))
        return vectors


def fine_tune(encoder: Encoder, examples: Sequence[Example], epochs: int = ENCODER_EPOCHS, log: Callable[[str], None] = print) -> None:
    """Train the encoder to classify the pairs, each shown in both orders, with a softmax loss on (u, v, |u - v|)."""
    device = encoder.model.device
    rows = [(e.text_1, e.text_2, e.label) for e in examples] + [(e.text_2, e.text_1, e.label) for e in examples]
    head = nn.Linear(3 * encoder.model.config.hidden_size, 2).to(device)

    named = [*encoder.model.named_parameters(), *head.named_parameters()]
    no_decay = ("bias", "LayerNorm.weight", "layer_norm.weight")
    optimizer = torch.optim.AdamW(
        [
            {"params": [p for n, p in named if not n.endswith(no_decay)], "weight_decay": WEIGHT_DECAY},
            {"params": [p for n, p in named if n.endswith(no_decay)], "weight_decay": 0.0},
        ],
        lr=encoder.spec.learning_rate,
    )
    total = epochs * math.ceil(len(rows) / ENCODER_BATCH)
    warmup = encoder.spec.warmup_steps(len(examples))
    schedule = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda step: step / warmup if step < warmup else max(0.0, (total - step) / max(1, total - warmup))
    )

    encoder.train()
    for epoch in range(1, epochs + 1):
        random.shuffle(rows)
        losses = []
        for i in range(0, len(rows), ENCODER_BATCH):
            texts_1, texts_2, labels = zip(*rows[i : i + ENCODER_BATCH], strict=True)
            u, v = encoder(texts_1), encoder(texts_2)
            loss = nn.functional.cross_entropy(head(torch.cat([u, v, (u - v).abs()], dim=1)), torch.tensor(labels, device=device))
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_([p for _, p in named], MAX_GRAD_NORM)
            optimizer.step()
            schedule.step()
            losses.append(loss.detach())
        log(f"  {encoder.spec.name} epoch {epoch}/{epochs}: loss {torch.stack(losses).mean().item():.4f}")


def pair_features(pairs: Sequence[tuple[str, str]], encodings: Sequence[dict[str, Tensor]]) -> Tensor:
    """(u, v, u - v) from each encoder in turn, joined into one row per pair (Eq. 1)."""
    parts = []
    for vectors in encodings:
        u = torch.stack([vectors[a] for a, _ in pairs])
        v = torch.stack([vectors[b] for _, b in pairs])
        parts += [u, v, u - v]
    return torch.cat(parts, dim=1)


# --- Classifier -----------------------------------------------------------------------------


def afc_loss(probs: Tensor, labels: Tensor, class_mix: Tensor, gamma: float) -> Tensor:
    """Adaptive Focal Confidence loss (Eqs. 2-6), averaged over the batch.

    Focal loss, plus a penalty on overconfident predictions, plus the distance between the batch's
    average prediction and `class_mix`. That last term never looks at the batch's labels.
    """
    probs = probs.clamp(1e-7, 1 - 1e-7)
    p_true = probs.gather(1, labels.unsqueeze(1)).squeeze(1)
    focal = -((1 - p_true) ** gamma) * p_true.log()
    negative_entropy = (probs * probs.log()).sum(1)
    mix_distance = (class_mix * (class_mix / probs.mean(0)).log()).sum()
    return ALPHA * focal.mean() + LAMBDA_CONFIDENCE * negative_entropy.mean() + LAMBDA_CLASS_MIX * mix_distance


def build_classifier(n_features: int) -> nn.Sequential:
    net = nn.Sequential(
        nn.Linear(n_features, 1500), nn.ReLU(), nn.Dropout(0.2),
        nn.Linear(1500, 1000), nn.ReLU(), nn.Dropout(0.3),
        nn.Linear(1000, 2), nn.Softmax(dim=1),
    )  # [paper]
    for layer in net:
        if isinstance(layer, nn.Linear):  # the Keras defaults the released code relies on
            nn.init.xavier_uniform_(layer.weight)
            nn.init.zeros_(layer.bias)
    return net


@torch.no_grad()
def conflict_probabilities(classifier: nn.Module, features: Tensor) -> Tensor:
    classifier.eval()
    device = next(classifier.parameters()).device
    return torch.cat([classifier(x.to(device))[:, CONFLICT].cpu() for x in features.split(1024)])


def scores(probabilities: Tensor, labels: Tensor) -> dict[str, float]:
    predicted = (probabilities > 0.5).long()  # the class with the higher probability
    return {
        "accuracy": (predicted == labels).float().mean().item(),
        "macro_f1": float(f1_score(labels.numpy(), predicted.numpy(), average="macro")),
    }


def train_classifier(
    x: Tensor, y: Tensor, x_held_out: Tensor, y_held_out: Tensor, device: str, log: Callable[[str], None] = print
) -> tuple[nn.Sequential, list[dict]]:
    """Returns the classifier and one history entry per epoch.

    Gamma is GAMMA_BASE + ETA * held-out accuracy (Eq. 3). It starts at GAMMA_BASE and is updated
    after each epoch; the paper doesn't say when [ours].
    """
    classifier = build_classifier(x.shape[1]).to(device)
    optimizer = torch.optim.Adam(classifier.parameters(), lr=CLASSIFIER_LR, eps=1e-7)
    schedule = torch.optim.lr_scheduler.StepLR(optimizer, step_size=LR_DECAY_STEPS, gamma=LR_DECAY_RATE)
    class_mix = (torch.bincount(y, minlength=2) / len(y)).to(device)  # the training data's own mix [ours]
    x_train, y_train = x.to(device), y.to(device)

    gamma, history = GAMMA_BASE, []
    for epoch in range(1, CLASSIFIER_EPOCHS + 1):
        classifier.train()
        for batch in torch.randperm(len(y), device=device).split(CLASSIFIER_BATCH):
            loss = afc_loss(classifier(x_train[batch]), y_train[batch], class_mix, gamma)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            schedule.step()
        held_out = scores(conflict_probabilities(classifier, x_held_out), y_held_out)
        history.append({"epoch": epoch, "gamma": gamma, **held_out})
        log(f"  classifier epoch {epoch}: gamma {gamma:.3f}, held-out macro-F1 {held_out['macro_f1']:.4f}")
        gamma = GAMMA_BASE + ETA * held_out["accuracy"]
    return classifier, history


# --- The whole model ------------------------------------------------------------------------


def set_seed(seed: int) -> None:
    """Fixes the batch order, the new layers' starting weights and dropout."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


@dataclass
class Tsrcdf:
    encoders: list[Encoder]
    classifier: nn.Sequential

    def conflict_probabilities(self, pairs: Sequence[tuple[str, str]]) -> list[float]:
        texts = [t for pair in pairs for t in pair]
        features = pair_features(pairs, [e.encode(texts) for e in self.encoders])
        return conflict_probabilities(self.classifier, features).tolist()

    def save(self, folder: Path) -> None:
        folder.mkdir(parents=True, exist_ok=True)
        for e in self.encoders:
            torch.save(e.model.state_dict(), folder / f"{e.spec.name}.pt")
        torch.save(self.classifier.state_dict(), folder / "classifier.pt")

    @classmethod
    def load(cls, folder: Path, device: str) -> Tsrcdf:
        encoders = []
        for spec in (SBERT, SIMCSE):
            encoder = Encoder(spec)
            encoder.model.load_state_dict(torch.load(folder / f"{spec.name}.pt", map_location="cpu", weights_only=True))
            encoders.append(encoder.to(device))
        classifier = build_classifier(sum(3 * e.model.config.hidden_size for e in encoders))
        classifier.load_state_dict(torch.load(folder / "classifier.pt", map_location="cpu", weights_only=True))
        return cls(encoders, classifier.to(device))


def train(
    training: Sequence[Example], held_out: Sequence[Example], seed: int, device: str,
    encoder_epochs: int = ENCODER_EPOCHS, log: Callable[[str], None] = print,
) -> tuple[Tsrcdf, list[dict]]:
    set_seed(seed)
    encoders = [Encoder(spec).to(device) for spec in (SBERT, SIMCSE)]
    for encoder in encoders:
        fine_tune(encoder, training, epochs=encoder_epochs, log=log)

    everything = [*training, *held_out]
    texts = [t for e in everything for t in (e.text_1, e.text_2)]
    features = pair_features([(e.text_1, e.text_2) for e in everything], [e.encode(texts) for e in encoders])
    labels = torch.tensor([e.label for e in everything])
    n = len(training)
    classifier, history = train_classifier(features[:n], labels[:n], features[n:], labels[n:], device, log)
    return Tsrcdf(encoders, classifier), history
