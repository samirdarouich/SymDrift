import math
import logging

import numpy as np
import torch
from sklearn.datasets import make_circles
from torch_geometric.data import InMemoryDataset
from torch_geometric.transforms import Compose

from symdrift.datasets.transforms import FeaturizeMolecule, RemoveCOMConformer
from symdrift.datasets.utils import ConformerData

logger = logging.getLogger(__name__)

def make_spiral(n_samples, noise=0.01, start=0.0, stop=2 * math.pi, seed=None):
    if seed is not None:
        np.random.seed(seed)
    t = np.linspace(start, stop, n_samples)
    t += np.random.randn(n_samples) * 0.02

    r = 0.5 + 1.5 * (t - t.min()) / (t.max() - t.min() + 1e-8)
    x = r * np.cos(t) + np.random.randn(n_samples) * noise
    y = r * np.sin(t) + np.random.randn(n_samples) * noise

    return np.stack([x, y], axis=1).astype(np.float32)


def make_multi_spiral(n_samples_per_arm, n_arms=2, noise=0.01, seed=None):
    if seed is not None:
        np.random.seed(seed)
    points = []
    for i in range(n_arms):
        start = i * (2 * math.pi / n_arms)
        stop = start + 2 * math.pi
        arm = make_spiral(
            n_samples_per_arm,
            noise=noise,
            start=start,
            stop=stop,
        )
        points.append(arm)
    return np.concatenate(points, axis=0)


def make_checkerboard(n, noise=0.05, grid=4, seed=None):
    """Create a checkerboard pattern dataset."""
    if seed is not None:
        np.random.seed(seed)
    pts = []
    cell = 4.0 / grid
    for i in range(grid):
        for j in range(grid):
            if (i + j) % 2 == 0:
                pts.append(
                    np.random.uniform(
                        [-2 + i * cell, -2 + j * cell],
                        [-2 + (i + 1) * cell, -2 + (j + 1) * cell],
                        (n // (grid**2 // 2), 2),
                    )
                )
    c = np.vstack(pts)
    np.random.shuffle(c)
    return (c[:n] + np.random.randn(n, 2) * noise).astype(np.float32)


def make_pinwheel(n, n_arms=5, noise=0.05, seed=None):
    """Create a pinwheel pattern dataset."""
    if seed is not None:
        np.random.seed(seed)
    per_arm = n // n_arms
    pts = []
    for k in range(n_arms):
        r = np.linspace(0.1, 2.0, per_arm) + np.random.randn(per_arm) * 0.02
        theta = np.linspace(0, 0.8 * np.pi, per_arm) + k * 2 * np.pi / n_arms
        pts.append(
            np.column_stack(
                [
                    r * np.cos(theta) + np.random.randn(per_arm) * noise,
                    r * np.sin(theta) + np.random.randn(per_arm) * noise,
                ]
            )
        )
    c = np.vstack(pts)
    np.random.shuffle(c)
    return c[:n].astype(np.float32)


def make_rings(n, noise=0.03, seed=None):
    """Create concentric rings dataset."""
    X, _ = make_circles(n, noise=noise, factor=0.5, random_state=seed)
    return (X * 2).astype(np.float32)


def make_swissroll2d(n, noise=0.05, seed=None):
    """Create a 2D Swiss roll dataset."""
    if seed is not None:
        np.random.seed(seed)
    t = 1.5 * np.pi * (1 + 2 * np.random.rand(n))
    return (
        np.column_stack([t * np.cos(t) / 6, t * np.sin(t) / 6]).astype(np.float32)
        + np.random.randn(n, 2).astype(np.float32) * noise
    )



# ---------------------------------------------------------------------------
# All-carbon toy molecules (no hydrogens)
#
# The generators return the atoms in the order RDKit assigns to the bracket SMILES
# of the molecule (``dm.to_mol(smiles, ordered=True)``, as used by all SMILES-based
# transforms), so that bonds, automorphisms and orbit ids computed from the SMILES
# refer to the same atoms as the positions. The geometry is built along the
# chain/ring ("walk order") and then written out in RDKit order.
#
# RDKit order (checked with rdkit 2026.09):
#   chains  [C][C]...[C]:     walking from one end the indices are 0, 2, 4, ..., then
#                             the odd indices descending, e.g. 0-2-4-6-7-5-3-1 for 8 atoms
#   ring    [C]1[C][C][C][C][C]1: walking around the ring 3-1-0-2-4-5
# ToyConformerDataset verifies that the bonds agree with RDKit's.
# ---------------------------------------------------------------------------

KB = 8.617333e-5  # eV/K

# RDKit index of the k-th atom when walking around the six-membered ring
RING6_RDKIT_ORDER = [3, 1, 0, 2, 4, 5]


def chain_rdkit_order(n_atoms):
    """RDKit index of the k-th atom when walking along a linear carbon chain."""
    half = (n_atoms + 1) // 2
    return [2 * k if k < half else 2 * (n_atoms - 1 - k) + 1 for k in range(n_atoms)]


def to_rdkit_order(positions_walk, walk_order, ring=False):
    """
    Write positions given in walk order into RDKit atom order and build the
    corresponding bonded edge index (both directions).

    Args:
        positions_walk: (n_samples, n_atoms, 3), atom k is the k-th atom along the walk.
        walk_order: RDKit index of the k-th atom along the walk.
        ring: whether the last atom is bonded to the first one.

    Returns:
        positions: (n_samples, n_atoms, 3) in RDKit order.
        bonded_edge_index: (2, n_edges) in RDKit order.
    """
    walk_order = torch.as_tensor(walk_order, dtype=torch.long)
    positions = torch.empty_like(positions_walk)
    positions[:, walk_order] = positions_walk

    i = walk_order[:-1]
    j = walk_order[1:]
    if ring:
        i = torch.cat([i, walk_order[-1:]])
        j = torch.cat([j, walk_order[:1]])
    bonded_edge_index = torch.cat([torch.stack([i, j]), torch.stack([j, i])], dim=1)
    return positions, bonded_edge_index


def _get_generator(seed):
    generator = torch.Generator()
    if seed is not None:
        generator.manual_seed(seed)
    else:
        generator.seed()
    return generator


def generate_cc_harmonic_2d(n_samples=1000, r0=1.54, bond_k=8.0, T=300.0, seed=None):
    """
    C-C with a harmonic bond, Boltzmann distributed at temperature T, along the x-axis.

    Returns:
        positions: (n_samples, 2, 3) in RDKit order of [C][C]
        bonded_edge_index: (2, 2)
    """
    g = _get_generator(seed)
    r = torch.normal(r0, math.sqrt(KB * T / bond_k), size=(n_samples,), generator=g)

    positions = torch.zeros(n_samples, 2, 3)
    positions[:, 1, 0] = r
    return to_rdkit_order(positions, chain_rdkit_order(2))


def generate_ccc_harmonic_2d(
    n_samples=1000,
    r0=1.54,
    theta0=120.0,
    bond_k=5.0,
    angle_k=1.5,
    T=300.0,
    seed=None,
):
    """
    C-C-C in the xy-plane with harmonic bonds and angle, Boltzmann distributed at
    temperature T (T = 0 gives one rigid geometry).

    Returns:
        positions: (n_samples, 3, 3) in RDKit order of [C][C][C] (middle carbon = 2)
        bonded_edge_index: (2, 4)
    """
    g = _get_generator(seed)
    r1 = torch.normal(r0, math.sqrt(KB * T / bond_k), size=(n_samples,), generator=g)
    r2 = torch.normal(r0, math.sqrt(KB * T / bond_k), size=(n_samples,), generator=g)
    theta = torch.normal(
        math.radians(theta0), math.sqrt(KB * T / angle_k), size=(n_samples,), generator=g
    )

    # Walk order: end - middle - end, middle atom at the origin, angle between both bonds
    positions = torch.zeros(n_samples, 3, 3)
    positions[:, 0, 0] = -r1
    positions[:, 2, 0] = -r2 * torch.cos(theta)
    positions[:, 2, 1] = r2 * torch.sin(theta)
    return to_rdkit_order(positions, chain_rdkit_order(3))


def generate_cccccc_harmonic_2d(
    n_samples=1000,
    r0=1.54,
    bond_k=5.0,
    factor=1.25,
    T=300.0,
    seed=None,
):
    """
    Six-membered carbon ring in the xy-plane: a hexagon whose top and bottom atoms
    are stretched by ``factor``, with a Boltzmann distributed scale r.

    Returns:
        positions: (n_samples, 6, 3) in RDKit order of [C]1[C][C][C][C][C]1
        bonded_edge_index: (2, 12)
    """
    g = _get_generator(seed)
    r = torch.normal(r0, math.sqrt(KB * T / bond_k), size=(n_samples,), generator=g)
    h = factor * r
    sqrt3 = math.sqrt(3)

    # Walk order around the ring, starting at the top atom
    positions = torch.zeros(n_samples, 6, 3)
    positions[:, 0, 1] = h
    positions[:, 1, 0] = sqrt3 / 2 * r
    positions[:, 1, 1] = r / 2
    positions[:, 2, 0] = sqrt3 / 2 * r
    positions[:, 2, 1] = -r / 2
    positions[:, 3, 1] = -h
    positions[:, 4, 0] = -sqrt3 / 2 * r
    positions[:, 4, 1] = -r / 2
    positions[:, 5, 0] = -sqrt3 / 2 * r
    positions[:, 5, 1] = r / 2
    return to_rdkit_order(positions, RING6_RDKIT_ORDER, ring=True)


def generate_carbon_chain_2d(
    n_samples=1000,
    n_atoms=8,
    r0=1.60,
    theta0=90.0,
    bond_k=5.0,
    angle_k=1.5,
    T=300.0,
    seed=None,
):
    """
    2D zig-zag carbon chain with harmonic bond and angle fluctuations.

    Returns:
        positions: (n_samples, n_atoms, 3) in RDKit order of [C][C]...[C]
        bonded_edge_index: (2, 2 * (n_atoms - 1))
    """
    g = _get_generator(seed)
    r = torch.normal(
        r0, math.sqrt(KB * T / bond_k), size=(n_samples, n_atoms - 1), generator=g
    )
    theta = torch.normal(
        math.radians(theta0),
        math.sqrt(KB * T / angle_k),
        size=(n_samples, n_atoms - 2),
        generator=g,
    )

    # Direction of each bond: first along x, then rotate alternately by +/- theta
    directions = torch.zeros(n_samples, n_atoms - 1, 2)
    directions[:, 0] = torch.tensor([1.0, 0.0])
    for i in range(1, n_atoms - 1):
        sign = -1 if i % 2 == 0 else 1
        angle = sign * theta[:, i - 1]
        cos_a, sin_a = torch.cos(angle), torch.sin(angle)
        R = torch.stack(
            [
                torch.stack([cos_a, -sin_a], dim=1),
                torch.stack([sin_a, cos_a], dim=1),
            ],
            dim=1,
        )  # (n_samples, 2, 2)
        directions[:, i] = torch.bmm(directions[:, i - 1].unsqueeze(1), R).squeeze(1)

    # Walk order: integrate the bond vectors along the chain
    positions = torch.zeros(n_samples, n_atoms, 3)
    positions[:, 1:, :2] = torch.cumsum(directions * r.unsqueeze(-1), dim=1)
    return to_rdkit_order(positions, chain_rdkit_order(n_atoms))


def get_toy_smiles(name, n_atoms=None):
    """Bracket SMILES of the toy molecule: carbons with explicitly zero hydrogens."""
    if name == "cc":
        return "[C][C]"
    if name == "ccc":
        return "[C][C][C]"
    if name == "cccccc":
        return "[C]1[C][C][C][C][C]1"
    if name == "carbon_chain":
        return "[C]" * n_atoms
    raise ValueError(f"Unknown toy molecule: {name}")


TOY_MOLECULES = {
    "cc": generate_cc_harmonic_2d,
    "ccc": generate_ccc_harmonic_2d,
    "cccccc": generate_cccccc_harmonic_2d,
    "carbon_chain": generate_carbon_chain_2d,
}


def get_dataset(dataset_name="spiral", n_samples=10000, **kwargs):
    """
    Get a dataset by name.

    Args:
        dataset_name: 2D point clouds ("spiral", "checkerboard", "pinwheel", "rings",
            "swissroll") or toy molecules ("cc", "ccc", "cccccc", "carbon_chain").
        n_samples: number of samples to generate
        **kwargs: additional arguments for the dataset function

    Returns:
        point clouds: numpy array of shape (n_samples, 2)
        toy molecules: positions (n_samples, n_atoms, 3) and bonded edge index
            (2, n_edges), both in RDKit atom order, as numpy arrays
    """
    if dataset_name in TOY_MOLECULES:
        positions, bonded_edge_index = TOY_MOLECULES[dataset_name](
            n_samples=n_samples, **kwargs
        )
        return positions.numpy(), bonded_edge_index.numpy()

    seed = kwargs.get("seed", None)
    if dataset_name == "spiral":
        n_arms = kwargs.get("n_arms", 2)
        noise = kwargs.get("noise", 0.001)
        return make_multi_spiral(n_samples // n_arms, n_arms=n_arms, noise=noise, seed=seed)
    elif dataset_name == "checkerboard":
        noise = kwargs.get("noise", 0.05)
        grid = kwargs.get("grid", 4)
        return make_checkerboard(n_samples, noise=noise, grid=grid, seed=seed)
    elif dataset_name == "pinwheel":
        n_arms = kwargs.get("n_arms", 5)
        noise = kwargs.get("noise", 0.05)
        return make_pinwheel(n_samples, n_arms=n_arms, noise=noise, seed=seed)
    elif dataset_name == "rings":
        noise = kwargs.get("noise", 0.03)
        return make_rings(n_samples, noise=noise, seed=seed)
    elif dataset_name == "swissroll":
        noise = kwargs.get("noise", 0.05)
        return make_swissroll2d(n_samples, noise=noise, seed=seed)
    else:
        raise ValueError(f"Unknown dataset: {dataset_name}")


class ToyDataset(torch.utils.data.Dataset):
    def __init__(self, name="spiral", n_samples=10000, **kwargs):
        self.data = get_dataset(name, n_samples=n_samples, **kwargs)
        
        logger.info(f"Loaded dataset '{name}' with {n_samples} samples.")

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return torch.tensor(self.data[idx], dtype=torch.float32)


class ToyConformerDataset(InMemoryDataset):
    """
    One all-carbon toy molecule without hydrogens (bracket SMILES, e.g. ``[C][C][C]``)
    in the same format as ``ConformerDatasetInMemory``: an item holds the molecule
    with its conformers stacked in ``pos``. Bonds and atom features are computed from
    the SMILES by ``FeaturizeMolecule``, like for the real datasets. Symmetries
    (rotations, graph automorphisms) are added by the usual transforms.

    The conformers are Boltzmann samples of the harmonic toy potential at temperature
    T, in a fixed frame (T = 0 gives one rigid geometry, so one conformer suffices).
    Three independent ensembles are generated: item 0 (train), 1 (val), 2 (test).
    The splits repeat the item index ``n_train`` / ``n_val`` / ``n_test`` times, so
    an epoch consists of ``n_train`` accesses of the molecule, each with freshly
    sampled random transforms. The splits are exposed via ``self.splits`` (consumed
    by ``DataModule``), so no split file on disk is needed.

    Args:
        name: toy molecule ("cc", "ccc", "cccccc" or "carbon_chain").
        n_conformers: number of Boltzmann samples per ensemble.
        n_train / n_val / n_test: number of times the molecule appears in each split.
        T: temperature of the harmonic fluctuations.
        seed: seed for the generation.
        transform: PyG transform applied on access (e.g. augmentation).
        **kwargs: further arguments for the generator (e.g. r0, theta0, n_atoms).
    """

    def __init__(
        self,
        name="ccc",
        n_conformers=1,
        n_train=128,
        n_val=16,
        n_test=16,
        T=0.0,
        seed=None,
        transform=None,
        **kwargs,
    ):
        super().__init__(root=None, transform=transform)
        self.source = f"toy_{name}"

        # Generate the three ensembles in one go (positions in RDKit atom order)
        positions, bonded_edge_index = get_dataset(
            name, n_samples=3 * n_conformers, T=T, seed=seed, **kwargs
        )
        positions = torch.as_tensor(positions, dtype=torch.float)
        n_atoms = positions.shape[1]
        smiles = get_toy_smiles(name, n_atoms)

        # Same preprocessing as for the real conformer datasets
        pre_transform = Compose([RemoveCOMConformer(), FeaturizeMolecule()])
        atomic_numbers = torch.full((n_atoms,), 6, dtype=torch.long)  # carbons only

        data_list = []
        for k in range(3):
            pos_k = positions[k * n_conformers : (k + 1) * n_conformers]
            data = ConformerData(
                x=atomic_numbers,  # [num_atoms]
                x_conf=atomic_numbers.repeat(n_conformers),  # [num_conformers*num_atoms]
                pos=pos_k.reshape(-1, 3),  # [num_conformers*num_atoms, 3]
                conformer_index=torch.arange(n_conformers).repeat_interleave(n_atoms),
                num_atoms=torch.tensor(n_atoms, dtype=torch.long),
                num_conformers=torch.tensor(n_conformers, dtype=torch.long),
                smiles=smiles,
                formula=f"C{n_atoms}",
            )
            data_list.append(pre_transform(data))

        # The generator must produce the atoms in RDKit's order of the SMILES
        bonds_rdkit = set(map(tuple, data_list[0].bonded_edge_index.T.tolist()))
        bonds_generator = set(map(tuple, torch.as_tensor(bonded_edge_index).T.tolist()))
        if bonds_rdkit != bonds_generator:
            raise ValueError(
                f"Atom order of the '{name}' generator does not match RDKit's order of "
                f"{smiles}: generator bonds {sorted(bonds_generator)}, RDKit bonds "
                f"{sorted(bonds_rdkit)}. Update the hardcoded order in toy.py."
            )

        self._data, self.slices = self.collate(data_list)
        self.splits = {
            "train": np.full(n_train, 0, dtype=np.int64),
            "val": np.full(n_val, 1, dtype=np.int64),
            "test": np.full(n_test, 2, dtype=np.int64),
        }
        logger.info(
            f"Generated toy molecule '{name}' ({smiles}, T={T}) with {n_conformers} "
            f"conformer(s) per split."
        )
