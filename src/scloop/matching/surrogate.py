# Copyright 2025 Zhiyuan Yu (Heemskerk's lab, University of Michigan)
"""Learned surrogate of the H1 persistence of named loops, used as a differentiable
topology term when training the cross-dataset transfer map.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
from scipy.sparse import coo_matrix
from scipy.spatial.distance import pdist, squareform
from torch import nn

from ..data.ripser_lib import ripser  # type: ignore[import-not-found]

DEFAULT_SCALE_NEIGHBOR = 10


def cycle_to_edges(cycle: list[int], vertex_ids: list[int]) -> np.ndarray:
    """Global-id vertex cycle -> (m, 2) local edge array (i < j), GF(2)-reduced."""
    position = {int(v): i for i, v in enumerate(vertex_ids)}
    try:
        loop = np.array([position[int(v)] for v in cycle], dtype=np.int64)
    except KeyError as err:
        raise ValueError(f"cycle vertex {err} is not in the vertex set") from err
    if len(loop) > 1 and loop[0] == loop[-1]:
        loop = loop[:-1]
    nxt = np.roll(loop, -1)
    edges = np.stack([np.minimum(loop, nxt), np.maximum(loop, nxt)], axis=1)
    edges = edges[edges[:, 0] != edges[:, 1]]
    # an edge traversed twice cancels over GF(2)
    uniq, counts = np.unique(edges, axis=0, return_counts=True)
    return uniq[counts % 2 == 1]


def cloud_scale(coords: np.ndarray, k: int = DEFAULT_SCALE_NEIGHBOR) -> float:
    """Median distance to the k-th nearest neighbour."""
    dist = squareform(pdist(coords))
    k = min(k, len(coords) - 1)
    return float(np.median(np.partition(dist, k, axis=1)[:, k]))


def loop_persistence(
    coords: np.ndarray,
    cycles: list[np.ndarray],
    min_persistence: float = 0.25,
    threshold: float | None = None,
    scale_neighbor: int = DEFAULT_SCALE_NEIGHBOR,
) -> np.ndarray:
    """Exact (birth, death, present) of the H1 class carried by each cycle."""
    dist = squareform(pdist(np.asarray(coords, dtype=np.float64)))
    n = len(dist)
    thr = float(dist.max(axis=1).min()) if threshold is None else float(threshold)
    rows, cols = np.nonzero((dist <= thr) & ~np.eye(n, dtype=bool))
    result = ripser(
        coo_matrix((dist[rows, cols], (rows, cols)), shape=(n, n)), 2, 1, thr, True
    )
    births = np.asarray(result.births_and_deaths_by_dim[1][0], dtype=np.float64)
    deaths = np.asarray(result.births_and_deaths_by_dim[1][1], dtype=np.float64)
    deaths = np.minimum(np.where(np.isfinite(deaths), deaths, thr), thr)
    cocycle_keys = [
        np.unique(
            np.array(
                [
                    min(u, v) * n + max(u, v)
                    for (u, v), coeff in cocycle
                    if coeff % 2 == 1 and u != v
                ],
                dtype=np.int64,
            )
        )
        for cocycle in result.cocycles_by_dim[1]
    ]
    k = min(scale_neighbor, n - 1)
    scale = float(np.median(np.partition(dist, k, axis=1)[:, k]))

    out = np.zeros((len(cycles), 3), dtype=np.float64)
    for c, edges in enumerate(cycles):
        cycle_birth = float(dist[edges[:, 0], edges[:, 1]].max())
        keys = edges[:, 0] * n + edges[:, 1]
        parity = np.array(
            [np.isin(keys, ck, assume_unique=True).sum() % 2 for ck in cocycle_keys],
            dtype=bool,
        )
        alive = parity & (deaths > cycle_birth)
        if not alive.any():
            out[c] = (cycle_birth, cycle_birth, 0.0)
            continue
        idx = int(np.argmax(np.where(alive, deaths, -np.inf)))
        life = deaths[idx] - max(births[idx], cycle_birth)
        out[c] = (births[idx], deaths[idx], float(life > min_persistence * scale))
    return out


@dataclass
class AugmentConfig:
    """Random deformations that move, shrink and break loops, to cover what a transfer map
    can do to a cloud. Lengths are in units of the cloud's RMS radius unless noted."""

    n_per_source: int = 64
    squash_min: float = 0.1  # smallest per-axis scale after a random rotation
    warp_strength: float = 0.25  # amplitude of the random smooth displacement field
    warp_n_features: int = 8
    warp_frequency: float = 1.5  # spatial frequency of the field, per RMS radius
    pinch_probability: float = 0.5  # chance to contract the region around one loop
    pinch_min: float = (
        0.0  # smallest contraction factor (0 = loop collapses to a point)
    )
    jitter: float = 0.1  # isotropic noise, in units of the cloud scale
    min_persistence: float = 0.25  # presence cut, in units of the cloud scale


def augment_cloud(
    coords: np.ndarray,
    cycles: list[np.ndarray],
    rng: np.random.Generator,
    cfg: AugmentConfig,
) -> np.ndarray:
    x = np.asarray(coords, dtype=np.float64)
    x = x - x.mean(axis=0)
    dim = x.shape[1]
    radius = float(np.sqrt((x**2).sum(axis=1).mean())) + 1e-12
    q, _ = np.linalg.qr(rng.normal(size=(dim, dim)))
    x = x @ q @ np.diag(rng.uniform(cfg.squash_min, 1.0, dim)) @ q.T
    freq = rng.normal(0, cfg.warp_frequency / radius, (dim, cfg.warp_n_features))
    phase = rng.uniform(0, 2 * np.pi, cfg.warp_n_features)
    amp = rng.normal(0, 1, (cfg.warp_n_features, dim))
    x = x + cfg.warp_strength * radius / np.sqrt(cfg.warp_n_features) * (
        np.sin(x @ freq + phase) @ amp
    )
    if cycles and rng.uniform() < cfg.pinch_probability:
        cells = np.unique(cycles[rng.integers(len(cycles))])
        centre = x[cells].mean(axis=0)
        r_loop = float(np.linalg.norm(x[cells] - centre, axis=1).mean()) + 1e-12
        factor = rng.uniform(cfg.pinch_min, 1.0)
        # radial contraction: factor at the centre, back to 1 at twice the loop radius
        r = np.linalg.norm(x - centre, axis=1, keepdims=True)
        g = factor + (1 - factor) * np.minimum(1.0, (r / (2 * r_loop)) ** 2)
        x = centre + (x - centre) * g
    x = x + rng.normal(0, cfg.jitter * cloud_scale(x), x.shape)
    return x.astype(np.float32)


@dataclass
class SurrogateSample:
    coords: np.ndarray  # (n, D) float32
    cycles: list[np.ndarray]  # local edge arrays
    labels: np.ndarray  # (L, 3) birth, death, present


def build_training_set(
    sources: list[tuple[np.ndarray, list[np.ndarray]]],
    cfg: AugmentConfig,
    seed: int = 0,
    n_workers: int = 8,
) -> list[SurrogateSample]:
    """Label each source cloud and `cfg.n_per_source` deformations of it with exact PH."""
    jobs = []
    rng = np.random.default_rng(seed)
    for coords, cycles in sources:
        jobs.append((np.asarray(coords, dtype=np.float32), cycles))
        for _ in range(cfg.n_per_source):
            child = np.random.default_rng(rng.integers(2**63))
            jobs.append((augment_cloud(coords, cycles, child, cfg), cycles))

    def label(job):
        coords, cycles = job
        labels = loop_persistence(coords, cycles, min_persistence=cfg.min_persistence)
        return SurrogateSample(coords, cycles, labels.astype(np.float32))

    # ripser releases the GIL
    with ThreadPoolExecutor(max_workers=n_workers) as pool:
        return list(pool.map(label, jobs))


def _mlp(n_in: int, n_hidden: int, n_out: int, spectral: bool) -> nn.Sequential:
    def linear(a, b):
        layer = nn.Linear(a, b)
        return nn.utils.parametrizations.spectral_norm(layer) if spectral else layer

    return nn.Sequential(linear(n_in, n_hidden), nn.SiLU(), linear(n_hidden, n_out))


def _knn_lengths(
    x: torch.Tensor, k: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """kNN indices (B, n, k), lengths (B, n, k) ascending, cloud scale (B,) = median k-th."""
    n_batch = x.shape[0]
    with torch.no_grad():
        nbr = torch.cdist(x, x).topk(k + 1, largest=False).indices[..., 1:]
    x_nbr = x[torch.arange(n_batch, device=x.device)[:, None, None], nbr]
    length = (x[:, :, None, :] - x_nbr).pow(2).sum(-1).add(1e-12).sqrt()
    return nbr, length, length[..., -1].median(dim=1).values


def _loop_cells(
    cycles: list[torch.Tensor], n: int, device
) -> tuple[list, torch.Tensor]:
    cells = [torch.unique(e.flatten()) for e in cycles]
    mask = torch.zeros(len(cycles), n, device=device)
    for c, idx in enumerate(cells):
        mask[c, idx] = 1.0
    return cells, mask


def _cycle_geometry(x, cycles, cells, scale) -> torch.Tensor:
    """(B, L, 6): edge lengths along the cycle and cell distances to its centroid."""
    geometry = []
    for e, idx in zip(cycles, cells, strict=True):
        along = (x[:, e[:, 0]] - x[:, e[:, 1]]).norm(dim=-1) / scale[:, None]
        pts = x[:, idx]
        radial = (pts - pts.mean(1, keepdim=True)).norm(dim=-1) / scale[:, None]
        geometry.append(
            torch.stack(
                [
                    along.amax(1),
                    along.mean(1),
                    torch.log1p(along.sum(1)),
                    radial.mean(1),
                    radial.amin(1),
                    radial.amax(1),
                ],
                -1,
            )
        )
    return torch.stack(geometry, 1)


def _pool(h: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """h (B, L, n, H) -> masked mean, masked max, global mean over cells."""
    weight = mask / mask.sum(1, keepdim=True).clamp_min(1.0)
    return torch.cat(
        [
            torch.einsum("ln,blnh->blh", weight, h),
            h.masked_fill(mask[None, ..., None] == 0, -1e4).amax(2),
            h.mean(2),
        ],
        -1,
    )


def _outputs(out: torch.Tensor, scale: torch.Tensor, batched: bool) -> tuple:
    birth = scale[:, None] * F.softplus(out[..., 0])
    death = birth + scale[:, None] * F.softplus(out[..., 1])
    logit = out[..., 2]
    if not batched:
        return birth[0], death[0], logit[0], scale[0]
    return birth, death, logit, scale


def _point_features(x, length, scale, cells, mask) -> torch.Tensor:
    """(B, L, n, k + 3): kNN distances, on-loop bit, distance to the loop centroid and to
    the nearest loop cell, all / cloud scale."""
    n_batch, n, _ = x.shape
    rel = (length / scale[:, None, None])[:, None]  # (B, 1, n, k)
    per_loop = []
    for idx in cells:
        pts = x[:, idx]
        to_centre = (x - pts.mean(1, keepdim=True)).norm(dim=-1)
        diff = x[:, :, None, :] - pts[:, None, :, :]
        to_loop = diff.pow(2).sum(-1).add(1e-12).sqrt().amin(2)
        per_loop.append(torch.stack([to_centre, to_loop], -1) / scale[:, None, None])
    loop_dist = torch.stack(per_loop, 1)  # (B, L, n, 2)
    n_loops = len(cells)
    return torch.cat(
        [
            rel.expand(n_batch, n_loops, n, rel.shape[-1]),
            mask[None, ..., None].expand(n_batch, n_loops, n, 1),
            loop_dist,
        ],
        -1,
    )


class DistanceTransformerSurrogate(nn.Module):
    """Self-attention over all cells with a learned bias from pairwise distance / scale,
    so every cell sees the whole cloud (the hole's filling is a global property)."""

    def __init__(
        self,
        n_hidden: int = 64,
        n_layers: int = 2,
        n_heads: int = 4,
        k_neighbors: int = DEFAULT_SCALE_NEIGHBOR,
        spectral: bool = True,
    ):
        super().__init__()
        self.k = k_neighbors
        self.n_heads = n_heads
        self.embed = nn.Linear(k_neighbors + 3, n_hidden)
        self.distance_bias = nn.Sequential(
            nn.Linear(1, 16), nn.SiLU(), nn.Linear(16, n_heads)
        )
        self.qkv = nn.ModuleList(
            nn.Linear(n_hidden, 3 * n_hidden) for _ in range(n_layers)
        )
        self.proj = nn.ModuleList(
            nn.Linear(n_hidden, n_hidden) for _ in range(n_layers)
        )
        self.ffn = nn.ModuleList(
            _mlp(n_hidden, 2 * n_hidden, n_hidden, spectral) for _ in range(n_layers)
        )
        self.norm1 = nn.ModuleList(nn.LayerNorm(n_hidden) for _ in range(n_layers))
        self.norm2 = nn.ModuleList(nn.LayerNorm(n_hidden) for _ in range(n_layers))
        self.head = _mlp(3 * n_hidden + 6, n_hidden, 3, spectral)

    def forward(self, coords, cycles):
        batched = coords.dim() == 3
        x = coords if batched else coords[None]
        n_batch, n, _ = x.shape
        k = min(self.k, n - 1)
        _, length, scale = _knn_lengths(x, k)
        if k < self.k:
            length = F.pad(length, (0, self.k - k), value=0.0)
        cells, mask = _loop_cells(cycles, n, x.device)
        h = self.embed(_point_features(x, length, scale, cells, mask))  # (B, L, n, H)
        n_loops, hidden = h.shape[1], h.shape[-1]
        dh = hidden // self.n_heads
        dist = (x[:, :, None, :] - x[:, None, :, :]).pow(2).sum(-1).add(1e-12).sqrt()
        bias = self.distance_bias((dist / scale[:, None, None])[..., None])
        bias = bias.permute(0, 3, 1, 2)[:, None]  # (B, 1, heads, n, n)
        for qkv, proj, ffn, norm1, norm2 in zip(
            self.qkv, self.proj, self.ffn, self.norm1, self.norm2, strict=True
        ):
            q, k_, v = (
                qkv(norm1(h))
                .reshape(n_batch, n_loops, n, 3, self.n_heads, dh)
                .permute(3, 0, 1, 4, 2, 5)
            )
            att = torch.softmax(q @ k_.transpose(-1, -2) / dh**0.5 + bias, -1)
            out = (att @ v).permute(0, 1, 3, 2, 4).reshape(n_batch, n_loops, n, hidden)
            h = h + proj(out)
            h = h + ffn(norm2(h))
        out = self.head(
            torch.cat([_pool(h, mask), _cycle_geometry(x, cycles, cells, scale)], -1)
        )
        return _outputs(out, scale, batched)


class SurrogateEnsemble(nn.Module):
    """Independently initialised surrogates; the spread of their outputs flags inputs
    outside the training data."""

    def __init__(self, n_models: int = 3, **kwargs):
        super().__init__()
        self.models = nn.ModuleList(
            DistanceTransformerSurrogate(**kwargs) for _ in range(n_models)
        )

    def forward(self, coords: torch.Tensor, cycles: list[torch.Tensor]) -> dict:
        outs = [m(coords, cycles) for m in self.models]
        birth = torch.stack([o[0] for o in outs])
        death = torch.stack([o[1] for o in outs])
        logit = torch.stack([o[2] for o in outs])
        scale = outs[0][3]
        persistence = (death - birth) / (scale[..., None] if scale.dim() > 0 else scale)
        return {
            "birth": birth.mean(0),
            "death": death.mean(0),
            "logit": logit.mean(0),
            "scale": scale,
            "persistence_spread": persistence.std(0) if len(outs) > 1 else None,
        }


def _to_torch(sample: SurrogateSample, device) -> tuple:
    return (
        torch.from_numpy(sample.coords).to(device),
        [torch.from_numpy(e).long().to(device) for e in sample.cycles],
        torch.from_numpy(sample.labels).to(device),
    )


def _batch_loss(model: nn.Module, coords, cycles, labels) -> torch.Tensor:
    birth, death, logit, scale = model(coords, cycles)
    s = scale[:, None]
    bce = F.binary_cross_entropy_with_logits(logit, labels[..., 2])
    reg = F.smooth_l1_loss(birth / s, labels[..., 0] / s) + F.smooth_l1_loss(
        death / s, labels[..., 1] / s
    )
    return bce + reg


def _minibatches(
    samples: list[SurrogateSample], batch_size: int, rng: np.random.Generator, device
) -> list[tuple]:
    """Stack clouds that share cycles and shape into (B, n, D) batches."""
    groups: dict[tuple, list[SurrogateSample]] = {}
    for s in samples:
        groups.setdefault((id(s.cycles), s.coords.shape), []).append(s)
    batches = []
    for group in groups.values():
        cycles = [torch.from_numpy(e).long().to(device) for e in group[0].cycles]
        order = rng.permutation(len(group))
        for start in range(0, len(group), batch_size):
            chunk = [group[i] for i in order[start : start + batch_size]]
            batches.append(
                (
                    torch.from_numpy(np.stack([s.coords for s in chunk])).to(device),
                    cycles,
                    torch.from_numpy(np.stack([s.labels for s in chunk])).to(device),
                )
            )
    return batches


def _auc(score: np.ndarray, label: np.ndarray) -> float | None:
    pos, neg = score[label > 0.5], score[label <= 0.5]
    if len(pos) == 0 or len(neg) == 0:
        return None
    return float(
        (pos[:, None] > neg[None, :]).mean()
        + 0.5 * (pos[:, None] == neg[None, :]).mean()
    )


@torch.no_grad()
def evaluate_surrogate(model: nn.Module, samples: list[SurrogateSample]) -> dict:
    """MAE of birth/death in cloud-scale units, presence accuracy and AUC."""
    model.eval()
    device = next(model.parameters()).device
    rows = []
    for sample in samples:
        coords, cycles, labels = _to_torch(sample, device)
        out = model(coords, cycles)
        if isinstance(out, dict):
            birth, death, logit, scale = (
                out["birth"],
                out["death"],
                out["logit"],
                out["scale"],
            )
        else:
            birth, death, logit, scale = out
        rows.append(
            torch.stack(
                [
                    (birth - labels[:, 0]).abs() / scale,
                    (death - labels[:, 1]).abs() / scale,
                    logit,
                    labels[:, 2],
                ],
                1,
            ).cpu()
        )
    table = torch.cat(rows).numpy()
    return {
        "n_loops": len(table),
        "birth_mae": float(table[:, 0].mean()),
        "death_mae": float(table[:, 1].mean()),
        "presence_accuracy": float(((table[:, 2] > 0) == (table[:, 3] > 0.5)).mean()),
        "presence_auc": _auc(table[:, 2], table[:, 3]),
        "fraction_present": float(table[:, 3].mean()),
    }


def train_surrogate(
    samples: list[SurrogateSample],
    n_models: int = 3,
    n_epochs: int = 60,
    batch_size: int = 16,
    lr: float = 2e-3,
    weight_decay: float = 1e-4,
    validation_fraction: float = 0.15,
    seed: int = 0,
    device: str | None = None,
    model_kwargs: dict | None = None,
) -> tuple[SurrogateEnsemble, dict]:
    """Fit each ensemble member on the same labelled clouds; returns the frozen ensemble and
    held-out metrics."""
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(samples))
    n_val = max(1, round(validation_fraction * len(samples)))
    val = [samples[i] for i in order[:n_val]]
    train = [samples[i] for i in order[n_val:]]
    torch.manual_seed(seed)
    ensemble = SurrogateEnsemble(n_models=n_models, **(model_kwargs or {})).to(device)
    for model in ensemble.models:
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_epochs)
        model.train()
        for _ in range(n_epochs):
            batches = _minibatches(train, batch_size, rng, device)
            for i in rng.permutation(len(batches)):
                opt.zero_grad()
                _batch_loss(model, *batches[i]).backward()
                opt.step()
            sched.step()
    ensemble.eval()
    for p in ensemble.parameters():
        p.requires_grad_(False)
    return ensemble, {
        "validation": evaluate_surrogate(ensemble, val),
        "n_train": len(train),
    }


@dataclass
class TopologyTerm:
    """Topology loss on one query dataset's mapped cloud φ(query).

    presence: every query loop should still exist after mapping.
    rank: query loops keep their own-space persistence order (only the order, so the
        batch-distorted own-space scale never enters).
    align: matched query loops take the (birth, death) of their reference partner; only
        meaningful when the datasets are replicates.
    floor: no loop's persistence drops below `persistence_floor` (its value on the
        MSE-only map), so loops the presence term already treats as safe cannot shrink.

    Plain BCE puts most presence gradient on loops near the presence cut; per-loop
    `presence_weights` (1 / initial BCE) give every loop the same starting contribution.
    """

    surrogate: SurrogateEnsemble
    # model-input coords (padded shared embedding) of the query cells
    query_x: torch.Tensor
    cycles: list[torch.Tensor]
    target_dim: int
    own_persistence: torch.Tensor  # (L,) own-space persistence / own scale
    # (L, 2) partner (birth, death) in reference units, nan = unmatched
    align_targets: torch.Tensor
    align_scale: float = 1.0  # reference cloud scale, makes the align term unitless
    weight_presence: float = 1.0
    weight_rank: float = 1.0
    weight_align: float = 0.0
    weight_floor: float = 0.0
    rank_temperature: float = 0.1
    presence_weights: torch.Tensor | None = None  # (L,), None = plain mean
    persistence_floor: torch.Tensor | None = None  # (L,) in floor_units
    floor_units: str = (
        "scale"  # "scale": (death - birth) / cloud scale, "raw": death - birth
    )

    def loss(self, z: torch.Tensor) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        device = z.device
        self.surrogate.to(device)
        cycles = [c.to(device) for c in self.cycles]
        out = self.surrogate(z, cycles)
        parts: dict[str, torch.Tensor] = {}
        total = z.new_zeros(())
        if self.weight_presence > 0:
            bce = F.binary_cross_entropy_with_logits(
                out["logit"], torch.ones_like(out["logit"]), reduction="none"
            )
            if self.presence_weights is not None:
                bce = bce * self.presence_weights.to(device)
            parts["presence"] = bce.mean()
            total = total + self.weight_presence * parts["presence"]
        if self.weight_floor > 0 and self.persistence_floor is not None:
            floor = self.persistence_floor.to(device)
            pers = out["death"] - out["birth"]
            if self.floor_units == "scale":
                pers = pers / out["scale"]
            parts["floor"] = F.relu(1 - pers / floor).pow(2).mean()
            total = total + self.weight_floor * parts["floor"]
        if self.weight_rank > 0 and len(cycles) > 1:
            pers = (out["death"] - out["birth"]) / out["scale"]
            own = self.own_persistence.to(device)
            hi, lo = torch.nonzero(own[:, None] > own[None, :], as_tuple=True)
            if len(hi) > 0:
                parts["rank"] = F.softplus(
                    -(pers[hi] - pers[lo]) / self.rank_temperature
                ).mean()
                total = total + self.weight_rank * parts["rank"]
        if self.weight_align > 0:
            target = self.align_targets.to(device)
            matched = ~torch.isnan(target[:, 0])
            if matched.any():
                pred = torch.stack([out["birth"], out["death"]], 1)[matched]
                parts["align"] = (
                    ((pred - target[matched]) / self.align_scale).pow(2).sum(1).mean()
                )
                total = total + self.weight_align * parts["align"]
        if out["persistence_spread"] is not None:
            parts["ensemble_spread"] = out["persistence_spread"].mean().detach()
        return total, parts
