import os
import random
from typing import List, Optional, Union

import networkx as nx
import numpy as np
import pytorch_lightning as pl
import torch
from torch_geometric.data import Batch

from symdrift.alignment import brute_force_and_kabch_batched, kabsch_batched
from symdrift.utils import RankedLogger

logger = RankedLogger(__name__, rank_zero_only=True)

__all__ = ["TrainingVizLogger"]


def log_spaced_steps(max_step: int = 10**7, per_decade: int = 8) -> List[int]:
    """Steps 0, 1, 2, ... roughly log-spaced with `per_decade` points per decade."""
    steps = {0}
    k = 0
    while True:
        s = int(round(10 ** (k / per_decade)))
        if s > max_step:
            break
        steps.add(s)
        k += 1
    return sorted(steps)


def graph_automorphisms(edge_index: torch.Tensor, atomic_numbers: torch.Tensor):
    """All automorphisms of the molecular graph (node colour = atomic number).

    Returns a (P, n_atoms) tensor; perm[i] is the atom mapped to atom i.
    """
    n = len(atomic_numbers)
    g = nx.Graph()
    for i, z in enumerate(atomic_numbers.tolist()):
        g.add_node(i, z=z)
    g.add_edges_from(edge_index.t().tolist())
    gm = nx.algorithms.isomorphism.GraphMatcher(
        g, g, node_match=lambda a, b: a["z"] == b["z"]
    )
    perms = [[m[i] for i in range(n)] for m in gm.isomorphisms_iter()]
    return torch.tensor(perms, dtype=torch.long)


class TrainingVizLogger(pl.Callback):
    """
    Periodically generate samples for one fixed molecule from one fixed noise batch
    and save them (plus cheap metrics) to disk. Used to visualize the effect of
    training (e.g. collapse of BaseDrift vs. SymDrift). Does not alter training: the
    noise is drawn under a forked RNG and the forward pass runs under no_grad.

    Files written to `out_dir`:
        reference.pt      positive conformers, atomic numbers, bonds, automorphisms
        eps.pt            the fixed prior noise (n_samples, n_atoms, 3)
        step_<k>.pt       generated samples, aligned samples and metrics at step k

    With `log_drift=True`, step_<k>.pt additionally holds the drifting field of the
    module evaluated on the fixed samples (which are their own negatives, as in
    training): `drift` (V), `drift_pos` (attraction V+), `drift_neg` (repulsion V-) and
    `pos_drifted` (x + V, the regression target), plus the attraction kernel
    `kernel_pos` (T, S, n_conformers) and its per-temperature scale `kernel_scale`.
    Per temperature, V+ and V- are scaled by the same factor as V, so V = V+ - V- holds
    exactly for the normalized drift. For drift in an embedding space, V, V+ and V- are
    pulled back to coordinates (J^T V), so `pos_drifted` has no physical scale there.
    """

    def __init__(
        self,
        smiles: str,
        n_samples: int = 16,
        seed: int = 0,
        out_dir: str = "viz_log",
        steps: Union[str, List[int]] = "log",
        per_decade: int = 8,
        every: int = 1000,
        log_drift: bool = False,
    ):
        super().__init__()
        self.smiles = smiles
        self.n_samples = n_samples
        self.seed = seed
        self.out_dir = out_dir
        # "log": log-spaced, `per_decade` per decade (dense early on); "linear": every
        # `every` steps; otherwise an explicit list of steps. The last step is always logged.
        if steps == "log":
            self.steps = set(log_spaced_steps(per_decade=per_decade))
        elif steps == "linear":
            self.steps = None
            self.every = every
        else:
            self.steps = set(steps)
        self.log_drift = log_drift
        self.batch_neg = None
        self.batch_pos = None
        self._done = set()

    # ------------------------------------------------------------------ #
    def _find_molecule(self, trainer):
        dm = trainer.datamodule
        for ds in (dm.train_dataset, dm.val_dataset):
            if ds is None:
                continue
            for i in range(len(ds)):
                data = ds[i]
                # file_identifier is the SMILES used in the split files; data.smiles
                # is the atom-mapped SMILES
                if self.smiles in (getattr(data, "file_identifier", None), data.smiles):
                    return data
        raise ValueError(f"Molecule {self.smiles} not found in train/val split.")

    def on_fit_start(self, trainer, pl_module):
        # Keep all global RNG streams untouched, so training is identical w/o callback
        py_state, np_state = random.getstate(), np.random.get_state()
        devices = [pl_module.device] if pl_module.device.type == "cuda" else []
        with torch.random.fork_rng(devices=devices):
            torch.manual_seed(self.seed)
            data = self._find_molecule(trainer)
            batch = Batch.from_data_list([data], follow_batch=["x_conf"]).to(pl_module.device)
            self.batch_neg = pl_module.sample_negative_batch(batch, self.n_samples)
        self.batch_pos = batch
        random.setstate(py_state)
        np.random.set_state(np_state)

        n_atoms = int(data.num_atoms)
        self.n_atoms = n_atoms
        self.z = data.x.cpu()
        self.ref = data.pos.view(-1, n_atoms, 3).cpu()
        self.perms = graph_automorphisms(data.bonded_edge_index.cpu(), self.z)
        logger.info(
            f"TrainingVizLogger: {self.smiles}, {n_atoms} atoms, "
            f"{self.ref.shape[0]} conformers, {len(self.perms)} automorphisms"
        )

        if trainer.is_global_zero:
            os.makedirs(self.out_dir, exist_ok=True)
            torch.save(
                {
                    "smiles": self.smiles,
                    "pos": self.ref,
                    "z": self.z,
                    "bonded_edge_index": data.bonded_edge_index.cpu(),
                    "automorphisms": self.perms,
                },
                os.path.join(self.out_dir, "reference.pt"),
            )
            torch.save(
                self.batch_neg.pos.view(-1, n_atoms, 3).cpu(),
                os.path.join(self.out_dir, "eps.pt"),
            )

    # ------------------------------------------------------------------ #
    @torch.no_grad()
    def _metrics(self, x: torch.Tensor):
        """x: (S, n, 3) samples on cpu."""
        S, n, _ = x.shape
        C = self.ref.shape[0]

        d = torch.cdist(x, x)
        d = d + torch.eye(n) * 1e6
        min_dist = d.flatten(1).min(1).values
        rg = (x - x.mean(1, keepdim=True)).pow(2).sum(-1).mean(1).sqrt()

        # all (sample, reference) pairs
        xs = x.repeat_interleave(C, 0)
        ys = self.ref.repeat(S, 1, 1)

        # Kabsch only (align sample onto reference)
        xs_k, _ = kabsch_batched(ys, xs)
        rmsd_k = ((xs_k - ys).pow(2).sum(-1).mean(-1)).sqrt().view(S, C)

        # Kabsch + graph automorphisms (brute force)
        xs_p, _ = brute_force_and_kabch_batched(ys, xs, permutations=self.perms)
        rmsd_p = ((xs_p - ys).pow(2).sum(-1).mean(-1)).sqrt().view(S, C)

        best = rmsd_p.argmin(1)
        aligned = xs_p.view(S, C, n, 3)[torch.arange(S), best]
        # Also align everything to conformer 0 for a common plotting frame
        aligned_ref0 = xs_p.view(S, C, n, 3)[:, 0]

        return {
            "min_dist": min_dist,
            "rg": rg,
            "rmsd_kabsch": rmsd_k.min(1).values,
            "rmsd_perm": rmsd_p.min(1).values,
            "nearest_ref": best,
        }, aligned, aligned_ref0

    def _embed(self, embedder, x):
        """Embeddings of the samples x (S*n, 3) and of the conformers, as in training."""
        b, bn = self.batch_pos, self.batch_neg
        C = int(b.num_conformers[0])
        y_emb, _ = embedder(positions=b.pos, batch=b.conformer_index,
                            orbit_ids=b.orbit_ids.repeat(C))
        x_emb, _ = embedder(positions=x, batch=bn.batch, orbit_ids=bn.orbit_ids)
        return x_emb.view(bn.num_graphs, -1), y_emb.view(C, -1)

    @torch.no_grad()
    def _drift(self, pl_module, x):
        """
        Decompose the module's drift on x (S*n, 3) into V+ and V- per temperature.

        Returns V, V+, V- in coordinate space, the attraction kernel per temperature
        (T, S, C) and the per-temperature scale s_T applied to it. For drift in an
        embedding space, V, V+ and V- are pulled back to coordinates with the
        Jacobian of the embedding, J^T V, which is the direction the loss
        ||e(x) - sg(e(x) + V)||^2 moves x in (up to a constant factor).
        """
        field = pl_module.drifting_field
        embedder = getattr(pl_module, "embedder", None)
        temps, normalize = field.temperatures, field.normalize_drift
        b = self.batch_pos
        if embedder is None:
            xs, call = x, lambda t: field(
                x, b.pos, x, self.n_atoms,
                atomic_numbers_pos=b.x_conf, atomic_numbers_neg=self.batch_neg.x,
                permutations_pos=getattr(b, "automorphisms", None),
                temperatures=[t],
            )
        else:
            xs, ys = self._embed(embedder, x)
            call = lambda t: field(xs, ys, xs, temperatures=[t])  # noqa: E731
        V = torch.zeros_like(xs)
        V_pos = torch.zeros_like(xs)
        V_neg = torch.zeros_like(xs)
        kernels, scales = [], []
        try:
            field.normalize_drift = False
            for t in temps.tolist():
                _, v_pos, v_neg, _, _, w_pos, _ = call(t)
                v = v_pos - v_neg
                scale = 1.0 / (v.pow(2).mean().sqrt() + 1e-8) if normalize else 1.0
                V += v * scale
                V_pos += v_pos * scale
                V_neg += v_neg * scale
                kernels.append(w_pos[0])
                scales.append(float(scale))
        finally:
            field.set_temperatures(temps)
            field.normalize_drift = normalize

        if embedder is not None:
            with torch.enable_grad():
                xg = x.detach().requires_grad_(True)
                e, _ = self._embed(embedder, xg)
                V, V_pos, V_neg = [
                    torch.autograd.grad(e, xg, grad_outputs=g, retain_graph=True)[0]
                    for g in (V, V_pos, V_neg)
                ]
        return V, V_pos, V_neg, torch.stack(kernels), torch.tensor(scales)

    @torch.no_grad()
    def _log(self, trainer, pl_module, step):
        if self.batch_neg is None or step in self._done:
            return
        self._done.add(step)
        if not trainer.is_global_zero:
            return

        was_training = pl_module.model.training
        pl_module.model.eval()
        batch = self.batch_neg.clone()
        x = pl_module.model(batch)
        pl_module.model.train(was_training)

        extra = {}
        if self.log_drift:
            V, V_pos, V_neg, kernel_pos, kernel_scale = self._drift(pl_module, x)
            shape = (-1, self.n_atoms, 3)
            extra = {
                "drift": V.view(shape).float().cpu(),
                "drift_pos": V_pos.view(shape).float().cpu(),
                "drift_neg": V_neg.view(shape).float().cpu(),
                "pos_drifted": (x + V).view(shape).float().cpu(),
                "kernel_pos": kernel_pos.float().cpu(),
                "kernel_scale": kernel_scale.float(),
                "drift_space": "coordinate" if pl_module.embedder is None else "embedding",
            }

        x = x.view(-1, self.n_atoms, 3).float().cpu()
        metrics, aligned, aligned_ref0 = self._metrics(x)
        torch.save(
            {
                **extra,
                "step": step,
                "epoch": trainer.current_epoch,
                "pos": x,
                "pos_aligned": aligned,
                "pos_aligned_ref0": aligned_ref0,
                "z": self.z,
                "metrics": metrics,
            },
            os.path.join(self.out_dir, f"step_{step:08d}.pt"),
        )
        if trainer.logger is not None:
            trainer.logger.log_metrics(
                {
                    f"viz/{k}": v.float().mean().item()
                    for k, v in metrics.items()
                    if k != "nearest_ref"
                },
                step=step,
            )

    def on_train_batch_start(self, trainer, pl_module, batch, batch_idx):
        step = trainer.global_step
        if (step % self.every == 0) if self.steps is None else (step in self.steps):
            self._log(trainer, pl_module, step)

    def on_train_end(self, trainer, pl_module):
        self._log(trainer, pl_module, trainer.global_step)
