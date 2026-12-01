# Copyright 2025 Zhiyuan Yu (Heemskerk's lab, University of Michigan)
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Annotated, Any, Literal, NamedTuple, cast

import numpy as np
import pandas as pd
from anndata import AnnData
from loguru import logger
from pydantic import AfterValidator, ConfigDict, Field
from pydantic.dataclasses import dataclass
from rich.progress import Progress
from scipy.stats import ttest_ind

from ..computing import compute_diffmap
from ..computing.matching import compute_geometric_distance
from ..data.base_components import LoopClass, LoopClassEquivalence
from ..data.constants import (
    CROSS_MATCH_KEY,
    DEFAULT_AUTO_THRESHOLD_FACTOR,
    DEFAULT_CUTOFF_PVAL,
    DEFAULT_LOOP_DIST_METHOD,
    DEFAULT_N_MAX_WORKERS,
    DEFAULT_N_PERMUTATIONS,
    SCLOOP_UNS_KEY,
)
from ..data.containers import HomologyData
from ..data.metadata import CrossDatasetMatchingMeta
from ..data.types import (
    Count_t,
    CrossMatchRoutes,
    Index_t,
    LoopDistMethod,
    MultipleTestCorrectionMethod,
    Percent_t,
    PositiveFloat,
    Size_t,
)
from ..utils.logging import create_console, create_progress, ensure_logging
from ..utils.pvalues import correct_pvalues
from .cross_matching import CrossMatchSide, cross_match_loops_image
from .data_modules import nnRegressorDataModule
from .mlp import MLPregressor
from .nf import NeuralODEregressor


def _all_has_homology_data(adata_list: list[AnnData]) -> list[AnnData]:
    for i, adata in enumerate(adata_list):
        if SCLOOP_UNS_KEY not in adata.uns:
            raise ValueError(f"adata {i} has no loop data")
    return adata_list


@dataclass
class CrossLoopMatch:
    source_dataset_idx: Index_t
    target_dataset_idx: Index_t
    source_class_idx: Index_t
    target_class_idx: Index_t
    source_class_match_embedding: list[list[list[float]]]
    target_class_match_embedding: list[list[list[float]]]
    geometric_distance: PositiveFloat | None = None
    null_distribution_geometric_distance: list[PositiveFloat] | None = None
    pvalue_permutation: Percent_t | None = None
    pvalue_corrected_permutation: Percent_t | None = None
    match_method: CrossMatchRoutes = "geometric"
    t_stats_match: float | None = None
    pvalue_match: Percent_t | None = None
    pvalue_corrected_match: Percent_t | None = None
    topological_equivalence: LoopClassEquivalence | None = None
    image_loop_class: LoopClass | None = None


@dataclass(eq=False)
class TrackNode:
    rank: Size_t = 0

    def __post_init__(self):
        self.parent = self

    @property
    def is_representative(self):
        return self.parent is self

    def _get_representative(self) -> TrackNode:
        # path compression
        if self.parent is not self:
            self.parent = self.parent._get_representative()
        return self.parent  # type: ignore


class LoopClassIdx(
    NamedTuple
):  # By itself, fields can be any type. Within pydantic classes, field types will be checked.
    idx_dataset: Index_t
    idx_loop_class: Index_t


@dataclass
class LoopTrack:
    loop_classes: dict[LoopClassIdx, TrackNode] = Field(default_factory=dict)

    def _union(self, idx_source: LoopClassIdx, idx_target: LoopClassIdx):
        rep_a = self.loop_classes[idx_source]._get_representative()
        rep_b = self.loop_classes[idx_target]._get_representative()

        if rep_a is rep_b:
            return

        if rep_a.rank > rep_b.rank:
            rep_b.parent = rep_a
        elif rep_a.rank == rep_b.rank:
            rep_b.parent = rep_a
            rep_a.rank += 1
        else:
            rep_a.parent = rep_b

    def _get_tracks(self) -> list[list[LoopClassIdx]]:
        tracks = {}
        for idx_loop_class, loop_class in self.loop_classes.items():
            rep = loop_class._get_representative()
            if rep not in tracks:
                tracks[rep] = []
            tracks[rep].append(idx_loop_class)
        return list(tracks.values())


@dataclass
class CrossLoopMatchResult:
    n_permute: Count_t
    matches: dict[frozenset[Index_t], list[CrossLoopMatch]] = Field(
        default_factory=dict
    )
    tracks: list[list[LoopClassIdx]] | None = None

    def _compute_tracks(self):
        """Compute track from loop matches

        Parameters
        ----------
        param_name : type
        Description of parameter.

        Returns
        -------
        return_type
        Description of return value.
        """
        tracks = LoopTrack()
        for match_list in self.matches.values():
            for loop_match in match_list:
                idx_source = LoopClassIdx(
                    idx_dataset=loop_match.source_dataset_idx,
                    idx_loop_class=loop_match.source_class_idx,
                )
                idx_target = LoopClassIdx(
                    idx_dataset=loop_match.target_dataset_idx,
                    idx_loop_class=loop_match.target_class_idx,
                )
                if idx_source not in tracks.loop_classes:
                    tracks.loop_classes[idx_source] = TrackNode()
                if idx_target not in tracks.loop_classes:
                    tracks.loop_classes[idx_target] = TrackNode()
                tracks._union(idx_source=idx_source, idx_target=idx_target)
        self.tracks = tracks._get_tracks()

    def _to_dataframe(self) -> tuple[pd.DataFrame, pd.DataFrame]:
        if self.tracks is None:
            self._compute_tracks()
        assert self.tracks is not None

        track_rows = []
        loop_to_track_id = {}

        all_dataset_indices = set()
        for track in self.tracks:
            for loop_idx in track:
                all_dataset_indices.add(loop_idx.idx_dataset)
        sorted_dataset_indices = sorted(list(all_dataset_indices))

        for track_id, track in enumerate(self.tracks):
            row: dict[str, Any] = {"track_id": track_id}
            for ds_idx in sorted_dataset_indices:
                row[f"dataset_{ds_idx}"] = None

            dataset_loops = {}
            for loop in track:
                loop_to_track_id[(loop.idx_dataset, loop.idx_loop_class)] = track_id
                if loop.idx_dataset not in dataset_loops:
                    dataset_loops[loop.idx_dataset] = []
                dataset_loops[loop.idx_dataset].append(loop.idx_loop_class)

            for ds_idx, loops in dataset_loops.items():
                row[f"dataset_{ds_idx}"] = tuple(sorted(loops))

            track_rows.append(row)

        tracks_df = pd.DataFrame(track_rows)
        try:
            cols = ["track_id"] + [f"dataset_{i}" for i in sorted_dataset_indices]
            tracks_df = tracks_df[cols]
        except KeyError:
            tracks_df = None

        match_rows = []
        for match_list in self.matches.values():
            for m in match_list:
                t_id = loop_to_track_id.get((m.source_dataset_idx, m.source_class_idx))
                t_stat = m.t_stats_match if m.t_stats_match is not None else np.nan
                p_val = m.pvalue_match if m.pvalue_match is not None else np.nan
                p_val_corr = (
                    m.pvalue_corrected_match
                    if m.pvalue_corrected_match is not None
                    else np.nan
                )

                match_rows.append(
                    {
                        "track_id": t_id,
                        "dataset_a_idx": m.source_dataset_idx,
                        "dataset_b_idx": m.target_dataset_idx,
                        "loop_a_idx": m.source_class_idx,
                        "loop_b_idx": m.target_class_idx,
                        "match_method": m.match_method,
                        "geometric_distance": m.geometric_distance
                        if m.geometric_distance is not None
                        else np.nan,
                        "t_statistic": t_stat,
                        "p_value_match": p_val,
                        "p_value_corrected": p_val_corr,
                    }
                )

        matches_df = pd.DataFrame(match_rows)
        if not matches_df.empty:
            matches_df = matches_df.sort_values("track_id").reset_index(drop=True)

        return cast(pd.DataFrame, tracks_df), matches_df


@dataclass(config=ConfigDict(arbitrary_types_allowed=True))
class CrossDatasetMatcher:
    adata_list: Annotated[list[AnnData], AfterValidator(_all_has_homology_data)]
    meta: CrossDatasetMatchingMeta
    homology_data_list: list[HomologyData] = Field(default_factory=list)
    mapping_model: MLPregressor | NeuralODEregressor | None = None
    loop_matching_result: CrossLoopMatchResult | None = None
    topology_report: dict | None = None

    _nf_input_dim: int | None = None
    _nf_target_dim: int | None = None
    _nf_max_dim: int | None = None

    def __post_init__(self):
        for adata in self.adata_list:
            self.homology_data_list.append(adata.uns[SCLOOP_UNS_KEY])

    def _train_reference_mapping(self, **model_kwargs):
        ref_idx = self.meta.reference_idx
        ref_adata = self.adata_list[ref_idx]

        X = np.array(ref_adata.obsm[self.meta.shared_embedding_key], dtype=np.float32)
        Y = np.array(
            ref_adata.obsm[self.meta.reference_embedding_keys[ref_idx]],
            dtype=np.float32,
        )

        if self.meta.model_type == "nf":
            self._nf_input_dim = X.shape[1]
            self._nf_target_dim = Y.shape[1]
            self._nf_max_dim = max(self._nf_input_dim, self._nf_target_dim)

            if self._nf_input_dim < self._nf_max_dim:
                pad_width = ((0, 0), (0, self._nf_max_dim - self._nf_input_dim))
                X = np.pad(X, pad_width, mode="constant")

            if self._nf_target_dim < self._nf_max_dim:
                pad_width = ((0, 0), (0, self._nf_max_dim - self._nf_target_dim))
                Y = np.pad(Y, pad_width, mode="constant")

        data_module = nnRegressorDataModule(x=X, y=Y)

        max_epochs = model_kwargs.pop("max_epochs", 100)

        match self.meta.model_type:
            case "mlp":
                self.mapping_model = MLPregressor(data=data_module, **model_kwargs)
            case "nf":
                import torch

                t_span = torch.linspace(0, 1, 2)
                self.mapping_model = NeuralODEregressor(
                    data_module, t_span=t_span, **model_kwargs
                )
            case _:
                raise ValueError(f"unknown model_type: {self.meta.model_type}")

        ensure_logging()
        logger.info(
            f"Training reference mapping ({self.meta.model_type}): "
            f"{X.shape[0]} samples, {X.shape[1]}D -> {Y.shape[1]}D, "
            f"max_epochs={max_epochs}"
        )
        self.mapping_model.fit(max_epochs=max_epochs)
        trainer = getattr(self.mapping_model, "trainer", None)
        final_loss = (
            trainer.callback_metrics.get("train_loss_epoch")
            if trainer is not None
            else None
        )
        if final_loss is not None:
            logger.success(
                f"Reference mapping trained (final train loss {float(final_loss):.4g})"
            )
        else:
            logger.success("Reference mapping trained")

    def _pad_nf_input(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=np.float32)
        if self.meta.model_type == "nf":
            assert self._nf_max_dim is not None
            if x.shape[1] < self._nf_max_dim:
                x = np.pad(x, ((0, 0), (0, self._nf_max_dim - x.shape[1])))
        return x

    def _map_to_reference(self, shared_emb: np.ndarray) -> np.ndarray:
        assert self.mapping_model is not None
        ref_emb = self.mapping_model.predict_new(self._pad_nf_input(shared_emb))
        if self.meta.model_type == "nf":
            assert self._nf_target_dim is not None
            ref_emb = ref_emb[:, : self._nf_target_dim]
        return ref_emb

    def _topology_side(self, dataset_idx: Index_t) -> dict:
        """PH vertex cloud and loop cycles of one dataset.

        cloud: the reference's target embedding for the reference (where φ(query) lives),
        the PH embedding for a query. Cycles are the first valid representative of each
        selected loop class, as local edge arrays over the PH vertex set.
        """
        from .surrogate import cycle_to_edges

        adata = self.adata_list[dataset_idx]
        hd = self.homology_data_list[dataset_idx]
        assert hd.meta.preprocess is not None
        vertex_ids = list(hd._original_vertex_ids)
        cloud_key = (
            self.meta.reference_embedding_keys[dataset_idx]
            if dataset_idx == self.meta.reference_idx
            else f"X_{hd.meta.preprocess.embedding_method}"
        )
        cycles, class_position = [], {}
        for class_idx, loop_class in enumerate(hd.selected_loop_classes):
            if loop_class is None or not loop_class.representatives:
                continue
            reps = loop_class.filter_valid(loop_class.representatives)
            if not reps:
                continue
            try:
                edges = cycle_to_edges(reps[0], vertex_ids)
            except ValueError as err:
                logger.warning(
                    f"dataset {dataset_idx} loop {class_idx} skipped for topology: {err}"
                )
                continue
            if len(edges) < 3:
                continue
            class_position[class_idx] = len(cycles)
            cycles.append(edges)
        return {
            "cloud": np.asarray(adata.obsm[cloud_key], dtype=np.float32)[vertex_ids],
            "shared": np.asarray(
                adata.obsm[self.meta.shared_embedding_key], dtype=np.float32
            )[vertex_ids],
            "cycles": cycles,
            "class_position": class_position,
        }

    def _topology_align_targets(
        self, sides: dict, min_persistence: float, kwargs_match: dict
    ) -> dict[int, dict[int, tuple[float, float]]]:
        """Cross-match on the current map and give each matched query loop its reference
        partner's exact (birth, death) in the reference target embedding."""
        from .surrogate import loop_persistence

        ref_idx = self.meta.reference_idx
        ref = sides[ref_idx]
        ref_labels = (
            loop_persistence(ref["cloud"], ref["cycles"], min_persistence)
            if ref["cycles"]
            else np.zeros((0, 3))
        )
        self._transform_all_to_reference()
        targets: dict[int, dict[int, tuple[float, float]]] = {}
        for q in sides:
            if q == ref_idx:
                continue
            source, target = min(q, ref_idx), max(q, ref_idx)
            matches = self._loops_cross_match_image(
                source_dataset_idx=source, target_dataset_idx=target, **kwargs_match
            )
            for source_class, target_class, _, _ in matches:
                q_class, r_class = (
                    (source_class, target_class)
                    if source == q
                    else (target_class, source_class)
                )
                q_pos = sides[q]["class_position"].get(q_class)
                r_pos = ref["class_position"].get(r_class)
                if q_pos is None or r_pos is None:
                    continue
                targets.setdefault(q, {})[q_pos] = (
                    float(ref_labels[r_pos, 0]),
                    float(ref_labels[r_pos, 1]),
                )
        # these matches only serve as alignment labels; the final matching reruns on the tuned map
        self.loop_matching_result = None
        return targets

    def _finetune_topology(
        self,
        n_epochs: int = 200,
        weight_presence: float = 1.0,
        weight_rank: float = 1.0,
        weight_align: float = 0.0,
        weight_floor: float = 0.0,
        presence_normalization: Literal["none", "initial"] = "none",
        floor_units: Literal["scale", "raw"] = "scale",
        rank_temperature: float = 0.1,
        n_surrogate_models: int = 3,
        n_surrogate_epochs: int = 60,
        kwargs_surrogate_model: dict | None = None,
        kwargs_augment: dict | None = None,
        kwargs_align_match: dict | None = None,
        n_workers: int = DEFAULT_N_MAX_WORKERS,
        seed: int = 0,
    ) -> dict:
        """Second training stage of the nf map: MSE plus surrogate topology terms on each query."""
        import torch
        import torch.nn.functional as F

        from .surrogate import (
            AugmentConfig,
            TopologyTerm,
            build_training_set,
            cloud_scale,
            loop_persistence,
            train_surrogate,
        )

        if not isinstance(self.mapping_model, NeuralODEregressor):
            raise TypeError("topology fine-tuning needs model_type='nf'")
        report: dict = {"queries": {}}
        if (
            weight_presence == 0
            and weight_rank == 0
            and weight_align == 0
            and weight_floor == 0
        ):
            self.mapping_model.fit(max_epochs=n_epochs)
            self.topology_report = report
            return report

        ensure_logging()
        cfg = AugmentConfig(**(kwargs_augment or {}))
        ref_idx = self.meta.reference_idx
        sides = {i: self._topology_side(i) for i in range(len(self.adata_list))}
        ref = sides[ref_idx]
        align_targets = (
            self._topology_align_targets(
                sides, cfg.min_persistence, kwargs_align_match or {"verbose": False}
            )
            if weight_align > 0
            else {}
        )

        terms = []
        for q, side in sides.items():
            if q == ref_idx or not side["cycles"]:
                continue
            cycles = side["cycles"]
            mapped = self._map_to_reference(side["shared"])
            sources = [
                (side["cloud"], cycles),
                (side["shared"], cycles),
                (mapped, cycles),
            ]
            if ref["cycles"]:
                sources.append((ref["cloud"], ref["cycles"]))
            samples = build_training_set(
                sources, cfg, seed=seed + q, n_workers=n_workers
            )
            surrogate, metrics = train_surrogate(
                samples,
                n_models=n_surrogate_models,
                n_epochs=n_surrogate_epochs,
                seed=seed + q,
                model_kwargs=kwargs_surrogate_model,
            )
            logger.info(f"Surrogate for dataset {q}: {metrics['validation']}")
            own = loop_persistence(side["cloud"], cycles, cfg.min_persistence)
            align = np.full((len(cycles), 2), np.nan, dtype=np.float32)
            for pos, partner in align_targets.get(q, {}).items():
                align[pos] = partner
            assert self._nf_target_dim is not None
            # surrogate on the stage-1 map: presence weights and persistence floors
            device = next(surrogate.parameters()).device
            with torch.no_grad():
                start = surrogate(
                    torch.from_numpy(mapped).to(device),
                    [torch.from_numpy(c).to(device) for c in cycles],
                )
            start_bce = F.binary_cross_entropy_with_logits(
                start["logit"], torch.ones_like(start["logit"]), reduction="none"
            ).cpu()
            start_persistence = start["death"] - start["birth"]
            if floor_units == "scale":
                start_persistence = start_persistence / start["scale"]
            start_persistence = start_persistence.cpu().clamp_min(1e-3)
            terms.append(
                TopologyTerm(
                    surrogate=surrogate,
                    query_x=torch.from_numpy(self._pad_nf_input(side["shared"])),
                    cycles=[torch.from_numpy(c) for c in cycles],
                    target_dim=self._nf_target_dim,
                    own_persistence=torch.tensor(
                        (own[:, 1] - own[:, 0]) / cloud_scale(side["cloud"]),
                        dtype=torch.float32,
                    ),
                    align_targets=torch.from_numpy(align),
                    align_scale=cloud_scale(ref["cloud"]),
                    weight_presence=weight_presence,
                    weight_rank=weight_rank,
                    weight_align=weight_align,
                    weight_floor=weight_floor,
                    rank_temperature=rank_temperature,
                    presence_weights=1 / start_bce.clamp_min(1e-3)
                    if presence_normalization == "initial"
                    else None,
                    persistence_floor=start_persistence,
                    floor_units=floor_units,
                )
            )
            report["queries"][q] = {
                "surrogate": metrics,
                "n_samples": len(samples),
                "n_aligned": int((~np.isnan(align[:, 0])).sum()),
                "stage1_surrogate_bce": start_bce.tolist(),
                "stage1_surrogate_persistence": start_persistence.tolist(),
                "own_labels": own.tolist(),
                "stage1_mapped_labels": loop_persistence(
                    mapped, cycles, cfg.min_persistence
                ).tolist(),
            }

        self.mapping_model.topology_terms = terms
        logger.info(
            f"Topology fine-tuning: {n_epochs} epochs, {len(terms)} query term(s)"
        )
        self.mapping_model.fit(max_epochs=n_epochs)
        self.mapping_model.topology_terms = []

        # exact PH next to the surrogate on the final map: a gap means φ exploited the surrogate
        for term, (q, record) in zip(terms, report["queries"].items(), strict=True):
            mapped = self._map_to_reference(sides[q]["shared"])
            record["final_mapped_labels"] = loop_persistence(
                mapped, sides[q]["cycles"], cfg.min_persistence
            ).tolist()
            with torch.no_grad():
                out = term.surrogate(
                    torch.from_numpy(mapped).to(
                        next(term.surrogate.parameters()).device
                    ),
                    [
                        c.to(next(term.surrogate.parameters()).device)
                        for c in term.cycles
                    ],
                )
            record["final_surrogate"] = {
                "birth": out["birth"].cpu().tolist(),
                "death": out["death"].cpu().tolist(),
                "presence_probability": torch.sigmoid(out["logit"]).cpu().tolist(),
            }
        self.topology_report = report
        return report

    def _compute_joint_reembedding(
        self,
        n_neighbors: int = 15,
        n_comps: int = 15,
        reembed_method: Literal["diffmap", "umap"] = "diffmap",
    ):
        embeddings = [adata.obsm[CROSS_MATCH_KEY] for adata in self.adata_list]
        embeddings_arr = np.concatenate(embeddings, axis=0)

        adata_joint = AnnData(X=np.zeros((embeddings_arr.shape[0], 1)))
        adata_joint.obsm["X_aligned"] = embeddings_arr

        if reembed_method == "diffmap":
            diffmap = compute_diffmap(
                adata_joint,
                n_comps=n_comps,
                n_neighbors=n_neighbors,
                use_rep="X_aligned",
                key_added_neighbors="neighbors_scloop_reembed",
            )
            embedding_joint = diffmap.diffmap_coords
        elif reembed_method == "umap":
            import scanpy as sc

            sc.pp.neighbors(
                adata_joint,
                use_rep="X_aligned",
                n_neighbors=n_neighbors,
                method="gauss",
                key_added="neighbors_scloop_reembed",
            )
            sc.tl.umap(
                adata_joint,
                n_components=min(2, n_comps),
                neighbors_key="neighbors_scloop_reembed",
            )
            embedding_joint = adata_joint.obsm["X_umap"]
        else:
            raise ValueError(f"Unknown re-embedding method: {reembed_method}")

        current_idx = 0
        for adata in self.adata_list:
            n_obs = adata.n_obs
            adata.obsm[CROSS_MATCH_KEY] = embedding_joint[
                current_idx : current_idx + n_obs
            ]
            current_idx += n_obs

    def _transform_all_to_reference(self):
        ref_idx = self.meta.reference_idx
        ref_key = self.meta.reference_embedding_keys[ref_idx]

        for dataset_idx, adata in enumerate(self.adata_list):
            if dataset_idx == ref_idx:
                ref_emb = adata.obsm[ref_key]
            else:
                ref_emb = self._map_to_reference(
                    np.asarray(adata.obsm[self.meta.shared_embedding_key])
                )

            adata.obsm[CROSS_MATCH_KEY] = ref_emb

    def _get_loop_class_embedding(
        self,
        dataset_idx: Index_t,
        class_idx: Index_t,
        include_bootstrap: bool = True,
    ) -> list[list[list[float]]]:
        embedding = self.adata_list[dataset_idx].obsm[CROSS_MATCH_KEY]
        assert embedding is not None
        assert type(embedding) is np.ndarray
        hd = self.homology_data_list[dataset_idx]
        return hd._get_loop_embedding(
            selector=class_idx,
            include_bootstrap=include_bootstrap,
            embedding_alt=embedding,
        )

    def _compute_pairwise_distances_permutation(
        self,
        n_permute: Count_t,
        source_dataset_idx: Index_t,
        target_dataset_idx: Index_t,
        source_loop_classes: list[Index_t],
        target_loop_classes: list[Index_t],
        include_bootstrap: bool = True,
        method: LoopDistMethod = DEFAULT_LOOP_DIST_METHOD,
        n_max_workers: Count_t = DEFAULT_N_MAX_WORKERS,
        progress: Progress | None = None,
    ):
        n_source_loop_classes = len(source_loop_classes)
        n_target_loop_classes = len(target_loop_classes)

        source_embedding = self.adata_list[source_dataset_idx].obsm[CROSS_MATCH_KEY]
        target_embedding = self.adata_list[target_dataset_idx].obsm[CROSS_MATCH_KEY]
        assert source_embedding is not None
        assert type(source_embedding) is np.ndarray
        assert target_embedding is not None
        assert type(target_embedding) is np.ndarray

        source_hd = self.homology_data_list[source_dataset_idx]
        target_hd = self.homology_data_list[target_dataset_idx]
        embedding_source_classes = [
            source_hd._get_loop_embedding(
                selector=idx_class,
                include_bootstrap=include_bootstrap,
                embedding_alt=source_embedding,
            )
            for idx_class in source_loop_classes
        ]
        embedding_target_classes = [
            target_hd._get_loop_embedding(
                selector=idx_class,
                include_bootstrap=include_bootstrap,
                embedding_alt=target_embedding,
            )
            for idx_class in target_loop_classes
        ]

        # original distances stored at index 0
        pairwise_result_matrix = np.full(
            (n_permute + 1, n_source_loop_classes, n_target_loop_classes), np.nan
        )

        n_total_tasks = (n_permute + 1) * n_source_loop_classes * n_target_loop_classes
        task_id = None
        if progress is not None:
            task_id = progress.add_task("[cyan]Permutation tests", total=n_total_tasks)

        with ThreadPoolExecutor(max_workers=n_max_workers) as executor:
            tasks = {}
            for idx_permute in range(n_permute + 1):
                for i in range(n_source_loop_classes):
                    for j in range(n_target_loop_classes):
                        embedding_source = embedding_source_classes[i]
                        embedding_target = embedding_target_classes[j]
                        embedding_full = embedding_source + embedding_target

                        if not embedding_full:
                            continue

                        if idx_permute > 0:
                            n_source = len(embedding_source)
                            n_total = len(embedding_full)
                            permuted_indices = np.random.permutation(n_total)
                            embedding_source = [
                                embedding_full[k] for k in permuted_indices[:n_source]
                            ]
                            embedding_target = [
                                embedding_full[k] for k in permuted_indices[n_source:]
                            ]

                        task = executor.submit(
                            compute_geometric_distance,
                            source_coords_list=embedding_source,
                            target_coords_list=embedding_target,
                            method=method,
                            n_workers=1,
                        )
                        tasks[task] = (idx_permute, i, j)

            for task in as_completed(tasks):
                idx_permute, i, j = tasks[task]
                distance = task.result()
                pairwise_result_matrix[idx_permute, i, j] = distance
                if progress is not None and task_id is not None:
                    progress.update(task_id, advance=1)

        return pairwise_result_matrix

    def _loops_cross_match(
        self,
        n_permute: Count_t = DEFAULT_N_PERMUTATIONS,
        source_dataset_idx: Index_t = 0,
        target_dataset_idx: Index_t = 1,
        method: LoopDistMethod = DEFAULT_LOOP_DIST_METHOD,
        include_bootstrap: bool = True,
        cutoff_pval: Percent_t = DEFAULT_CUTOFF_PVAL,
        method_pval_correction: MultipleTestCorrectionMethod
        | None = "benjamini-hochberg",
        verbose: bool = True,
    ):
        source_hd = self.homology_data_list[source_dataset_idx]
        target_hd = self.homology_data_list[target_dataset_idx]

        source_loop_classes = list(range(len(source_hd.selected_loop_classes)))
        target_loop_classes = list(range(len(target_hd.selected_loop_classes)))

        ensure_logging()
        console = create_console()
        progress_main = create_progress(console=console)

        if verbose:
            logger.info(
                f"Computing pairwise distances: {len(source_loop_classes)} source classes "
                f"x {len(target_loop_classes)} target classes, {n_permute} permutations"
            )

        with progress_main:
            pairwise_result_matrix = self._compute_pairwise_distances_permutation(
                n_permute=n_permute,
                source_dataset_idx=source_dataset_idx,
                target_dataset_idx=target_dataset_idx,
                source_loop_classes=source_loop_classes,
                target_loop_classes=target_loop_classes,
                include_bootstrap=include_bootstrap,
                method=method,
                progress=progress_main,
            )

        pairwise_result_pvalues = (
            np.sum(
                pairwise_result_matrix[1:, ...] >= pairwise_result_matrix[0, ...],
                axis=0,
            )
        ) / n_permute

        pairwise_result_pvalues_corrected = correct_pvalues(
            pairwise_result_pvalues, method=method_pval_correction
        )

        matched_mask = pairwise_result_pvalues_corrected > cutoff_pval
        unmatched_mask = ~matched_mask

        null_distributions = pairwise_result_matrix[1:, :, :]
        unmatched_nulls = null_distributions[:, unmatched_mask]
        pooled_unmatched_nulls = unmatched_nulls.ravel()
        pooled_unmatched_nulls = pooled_unmatched_nulls[
            ~np.isnan(pooled_unmatched_nulls)
        ]

        matched_indices = np.argwhere(matched_mask)
        matched_pvalues = []
        matched_t_stats = []
        for i, j in matched_indices:
            matched_null_dist = null_distributions[:, i, j]
            matched_null_dist = matched_null_dist[~np.isnan(matched_null_dist)]
            t_stats, p_val = ttest_ind(
                matched_null_dist,
                pooled_unmatched_nulls,
                equal_var=False,
                alternative="less",
            )
            matched_pvalues.append(p_val)
            matched_t_stats.append(t_stats)
        matched_pvalues_corrected = correct_pvalues(
            matched_pvalues, method=method_pval_correction
        )

        if self.loop_matching_result is None:
            self.loop_matching_result = CrossLoopMatchResult(n_permute=n_permute)

        dataset_key = frozenset([source_dataset_idx, target_dataset_idx])
        for idx, (i, j) in enumerate(matched_indices):
            loop_match = CrossLoopMatch(
                source_dataset_idx=source_dataset_idx,
                target_dataset_idx=target_dataset_idx,
                source_class_idx=int(i),
                target_class_idx=int(j),
                source_class_match_embedding=self._get_loop_class_embedding(
                    dataset_idx=source_dataset_idx,
                    class_idx=int(i),
                    include_bootstrap=include_bootstrap,
                ),
                target_class_match_embedding=self._get_loop_class_embedding(
                    dataset_idx=target_dataset_idx,
                    class_idx=int(j),
                    include_bootstrap=include_bootstrap,
                ),
                geometric_distance=float(pairwise_result_matrix[0, i, j]),
                null_distribution_geometric_distance=null_distributions[
                    1:, i, j
                ].tolist(),
                pvalue_permutation=float(pairwise_result_pvalues[i, j]),
                pvalue_corrected_permutation=float(
                    pairwise_result_pvalues_corrected[i, j]
                ),
                t_stats_match=float(matched_t_stats[idx]),
                pvalue_match=float(matched_pvalues[idx]),
                pvalue_corrected_match=float(matched_pvalues_corrected[idx]),
            )
            if dataset_key not in self.loop_matching_result.matches:
                self.loop_matching_result.matches[dataset_key] = []
            self.loop_matching_result.matches[dataset_key].append(loop_match)
            if verbose:
                logger.info(
                    f"Match found: dataset {source_dataset_idx} class {i} ↔ "
                    f"dataset {target_dataset_idx} class {j} "
                    f"(distance={loop_match.geometric_distance:.4f})"
                )

        if verbose:
            logger.success(
                f"Cross-dataset matching complete: {len(matched_indices)} matches found"
            )

    def _loops_cross_match_image(
        self,
        thresh: PositiveFloat | None = None,
        source_dataset_idx: Index_t = 0,
        target_dataset_idx: Index_t = 1,
        method: LoopDistMethod = DEFAULT_LOOP_DIST_METHOD,
        include_bootstrap: bool = True,
        kwargs_reconstruct: dict | None = None,
        kwargs_equivalence: dict | None = None,
        verbose: bool = True,
        **nei_kwargs,
    ) -> list[tuple[int, int, LoopClassEquivalence | None, LoopClass | None]]:
        ref_idx = self.meta.reference_idx
        sides: list[CrossMatchSide] = []
        for dataset_idx in (source_dataset_idx, target_dataset_idx):
            hd = self.homology_data_list[dataset_idx]
            sides.append(
                CrossMatchSide(
                    embedding=np.asarray(
                        self.adata_list[dataset_idx].obsm[CROSS_MATCH_KEY]
                    ),
                    loop_classes=hd.selected_loop_classes,
                    vertex_ids=hd._original_vertex_ids,
                    boundary_matrix_d1=hd.boundary_matrix_d1,
                    loop_attribute_mode="exact"
                    if dataset_idx == ref_idx
                    else "boundary",
                )
            )

        max_loop_death = max(
            (
                loop_class.death
                for side in sides
                for loop_class in side.loop_classes
                if loop_class is not None
            ),
            default=0.0,
        )
        if thresh is None:
            thresh = max_loop_death * DEFAULT_AUTO_THRESHOLD_FACTOR
            if verbose:
                logger.info(
                    f"Auto-threshold for image matching: largest loop death "
                    f"{max_loop_death:.4f}, using threshold {thresh:.4f} "
                    f"(factor={DEFAULT_AUTO_THRESHOLD_FACTOR})"
                )
        elif thresh <= max_loop_death:
            logger.warning(
                f"Image matching threshold {thresh:.4f} does not exceed the largest "
                f"loop death {max_loop_death:.4f}: image classes stay essential in the "
                "union filtration and cannot be paired by death simplex"
            )

        matches = cross_match_loops_image(
            source=sides[0],
            target=sides[1],
            thresh=thresh,
            kwargs_reconstruct=kwargs_reconstruct,
            kwargs_equivalence=kwargs_equivalence,
            **nei_kwargs,
        )

        if self.loop_matching_result is None:
            self.loop_matching_result = CrossLoopMatchResult(n_permute=0)

        dataset_key = frozenset([source_dataset_idx, target_dataset_idx])
        for source_class_idx, target_class_idx, equivalence, image_lc in matches:
            source_class_embedding = self._get_loop_class_embedding(
                dataset_idx=source_dataset_idx,
                class_idx=source_class_idx,
                include_bootstrap=include_bootstrap,
            )
            target_class_embedding = self._get_loop_class_embedding(
                dataset_idx=target_dataset_idx,
                class_idx=target_class_idx,
                include_bootstrap=include_bootstrap,
            )
            geometric_distance = None
            if source_class_embedding and target_class_embedding:
                geometric_distance = compute_geometric_distance(
                    source_coords_list=source_class_embedding,
                    target_coords_list=target_class_embedding,
                    method=method,
                    n_workers=1,
                )
            loop_match = CrossLoopMatch(
                source_dataset_idx=source_dataset_idx,
                target_dataset_idx=target_dataset_idx,
                source_class_idx=source_class_idx,
                target_class_idx=target_class_idx,
                source_class_match_embedding=source_class_embedding,
                target_class_match_embedding=target_class_embedding,
                geometric_distance=geometric_distance,
                match_method="image",
                topological_equivalence=equivalence,
                image_loop_class=image_lc,
            )
            if dataset_key not in self.loop_matching_result.matches:
                self.loop_matching_result.matches[dataset_key] = []
            self.loop_matching_result.matches[dataset_key].append(loop_match)
            if verbose:
                logger.info(
                    f"Match found: dataset {source_dataset_idx} class {source_class_idx} ↔ "
                    f"dataset {target_dataset_idx} class {target_class_idx}"
                )

        if verbose:
            logger.success(
                f"Image cross-dataset matching complete: {len(matches)} matches found"
            )
        return matches
