"""The connectome as a brain's fixed substrate: signed, normalized weights over
the real FlyWire v783 graph, and the anatomical pools a brain connects to.

Verified data used here: the graph (graph.py), each neuron's predicted
transmitter and class (annotations.py, flywire_annotations v3.2.0).

ASSUMPTIONS (none comes from the data; each is listed in substrate.json):
  - Sign by the PRESYNAPTIC neuron's top transmitter (one sign per neuron,
    Dale's principle): acetylcholine +1, GABA -1, glutamate -1, and the
    modulatory dopamine, serotonin and octopamine +1 -- the rule of Shiu et
    al. 2024 (Nature 634:210, doi 10.1038/s41586-024-07763-9). Neurons with
    no prediction (and the 14 without annotation) +1, the majority class.
  - Weight = sign x synapse count / the target's total input synapses, so a
    neuron's drive is a synapse-weighted mean of its inputs.
  - Pools by annotated class: visual, olfactory and mechanosensory sensory
    neurons; 'internal' = central + endocrine neurons (signals with no sense
    organ -- hunger, memory -- enter there); readout = descending + motor
    neurons (the brain's own way out to the body).

Stored as plain .npy files and memory-mapped, so every process on a host
(the live body and each evaluation worker) shares one copy in page cache.
"""
from __future__ import annotations

import json
import os

import numpy as np

from . import annotations as ann
from .graph import GRAPH_FILE, IDS_FILE

SIGN = {'acetylcholine': 1.0, 'gaba': -1.0, 'glutamate': -1.0,
        'dopamine': 1.0, 'serotonin': 1.0, 'octopamine': 1.0, '': 1.0}
POOLS = {
    'visual': lambda sc, cc: (sc == 'sensory') & (cc == 'visual'),
    'olfactory': lambda sc, cc: (sc == 'sensory') & (cc == 'olfactory'),
    'mechanosensory': lambda sc, cc: (sc == 'sensory') & (cc == 'mechanosensory'),
    'internal': lambda sc, cc: (sc == 'central') | (sc == 'endocrine'),
    'readout': lambda sc, cc: (sc == 'descending') | (sc == 'motor'),
}
FILES = ('indptr.npy', 'indices.npy', 'weights.npy', 'root_ids.npy', 'pools.npz', 'substrate.json')


def build(graph_dir: str, raw_dir: str, out_dir: str, log=print) -> dict:
    z = np.load(os.path.join(graph_dir, GRAPH_FILE))
    indptr, indices, syn = z['indptr'], z['indices'], z['syn_count']
    root_ids = np.load(os.path.join(graph_dir, IDS_FILE))
    n = root_ids.size
    cols, matched, unmatched = ann.table_for_graph(raw_dir, root_ids)
    nt = cols['top_nt']
    unknown_nt = sorted({v for v in set(nt.tolist()) if v not in SIGN})
    if unknown_nt:
        raise ValueError(f'transmitters without a sign rule: {unknown_nt}')
    sign = np.array([SIGN[v] for v in nt], np.float32)
    rows = np.repeat(np.arange(n, dtype=np.int32), np.diff(indptr))
    in_total = np.bincount(rows, weights=syn, minlength=n)
    in_total[in_total == 0] = 1.0
    w = (sign[indices] * syn / in_total[rows]).astype(np.float32)
    del rows
    sc, cc = cols['super_class'], cols['cell_class']
    pools = {k: np.flatnonzero(f(sc, cc)).astype(np.int32) for k, f in POOLS.items()}
    os.makedirs(out_dir, exist_ok=True)
    np.save(os.path.join(out_dir, 'indptr.npy'), indptr.astype(np.int32))
    np.save(os.path.join(out_dir, 'indices.npy'), indices)
    np.save(os.path.join(out_dir, 'weights.npy'), w)
    np.save(os.path.join(out_dir, 'root_ids.npy'), root_ids)
    np.savez(os.path.join(out_dir, 'pools.npz'), **pools)
    nt_counts = {k: int((nt == k).sum()) for k in SIGN}
    meta = {
        'neurons': int(n), 'edges': int(indices.size),
        'annotated_neurons': matched, 'annotation_rows_not_in_graph': unmatched,
        'neurons_without_annotation': int(n - matched),
        'excitatory_edges': int((w > 0).sum()), 'inhibitory_edges': int((w < 0).sum()),
        'top_nt_counts': nt_counts,
        'pools': {k: int(v.size) for k, v in pools.items()},
        'assumptions': [
            'sign by presynaptic top_nt: ACh +1, GABA -1, Glu -1, DA/5HT/OA +1 (Shiu et al. 2024, '
            'Nature 634:210); no prediction or no annotation +1',
            'weight = sign * synapse count / target total input synapses',
            'internal pool = central + endocrine neurons; readout = descending + motor neurons',
        ],
    }
    with open(os.path.join(out_dir, 'substrate.json'), 'w') as f:
        json.dump(meta, f, indent=1)
    log(f"substrate: {n:,} neurons, {indices.size:,} edges ({meta['inhibitory_edges']:,} inhibitory); "
        f"pools {meta['pools']}; wrote {out_dir}")
    return meta


class Substrate:
    """The loaded substrate, read-only and memory-mapped."""

    def __init__(self, d: str):
        import scipy.sparse as sp
        with open(os.path.join(d, 'substrate.json')) as f:
            self.meta = json.load(f)
        indptr = np.load(os.path.join(d, 'indptr.npy'), mmap_mode='r')
        indices = np.load(os.path.join(d, 'indices.npy'), mmap_mode='r')
        weights = np.load(os.path.join(d, 'weights.npy'), mmap_mode='r')
        self.root_ids = np.load(os.path.join(d, 'root_ids.npy'), mmap_mode='r')
        self.n = int(self.root_ids.size)
        self.W = sp.csr_matrix((weights, indices, indptr), shape=(self.n, self.n), copy=False)
        z = np.load(os.path.join(d, 'pools.npz'))
        self.pools = {k: z[k] for k in z.files}
        self.readout = self.pools['readout']
        self.edges = int(indices.size)
        self._id64 = np.asarray(self.root_ids).astype(np.int64)

    def index_of(self, root_id: int) -> int:
        i = int(np.searchsorted(self._id64, int(root_id)))
        if i >= self.n or self._id64[i] != int(root_id):
            raise KeyError(root_id)
        return i


_LOADED: dict[str, Substrate] = {}


def default_dir() -> str:
    """CAMBRIAN_CONNECTOME_DIR, or <repo>/data/connectome/substrate."""
    env = os.environ.get('CAMBRIAN_CONNECTOME_DIR')
    if env:
        return env
    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    return os.path.join(root, 'data', 'connectome', 'substrate')


def load(d: str | None = None) -> Substrate:
    """One substrate per process (and, being memory-mapped, one per host)."""
    d = d or default_dir()
    if d not in _LOADED:
        missing = [f for f in FILES if not os.path.exists(os.path.join(d, f))]
        if missing:
            raise FileNotFoundError(f'connectome substrate missing in {d}: {missing} '
                                    f'(run: python tools/connectome.py download build)')
        _LOADED[d] = Substrate(d)
    return _LOADED[d]
