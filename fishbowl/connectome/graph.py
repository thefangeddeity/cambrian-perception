"""Stage 3: the real connectome as a sparse graph.

Rows of the source file are (pre, post, neuropil) with a synapse count. The
graph sums counts over neuropils into one directed edge per neuron pair and
stores it as CSR indexed by TARGET (row = postsynaptic neuron, column =
presynaptic neuron), so one simulation step -- every neuron gathering its
inputs -- is a single sparse matrix-vector product.

Neurons are the full proofread list (proofread_root_ids_783.npy), so neurons
without connections keep a place. Internal index i is the position of the
root id in that list sorted ascending; the original ids are stored next to
the graph, and internal indices never replace them.

Dropped here, deliberately: per-neuropil counts (summed) and the predicted
neurotransmitter columns (not read). Both remain in data/raw."""
import hashlib
import json
import os
import time

import numpy as np
import pyarrow as pa
import pyarrow.ipc as ipc

from . import memory
from .provenance import DATASET, FILES

GRAPH_FILE = 'graph_783.npz'
IDS_FILE = 'root_ids_783.npy'
META_FILE = 'graph_783.json'


def _sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 22), b''):
            h.update(block)
    return h.hexdigest()


def estimate_build_mb(rows):
    # keys int64 + counts int32 + sort order int64 + sorted keys/counts
    return rows * (8 + 4 + 8 + 8 + 4) / 1e6 + 64


def build(conn_path, ids_path, out_dir, max_mem_mb=None, log=print):
    t0 = time.time()
    tr = memory.Tracker()
    ids = np.load(ids_path)
    if ids.dtype != np.uint64:
        raise ValueError(f'root ids are {ids.dtype}, expected uint64')
    if ids.size and ids.max() >= 2**63:
        raise ValueError('a root id does not fit int64')
    root_ids = np.sort(ids)
    if np.unique(root_ids).size != root_ids.size:
        raise ValueError('duplicate root ids in the proofread list')
    n = int(root_ids.size)
    if n >= 2**31:
        raise ValueError(f'{n} neurons do not fit int32 indices')
    ids64 = root_ids.astype(np.int64)

    reader = ipc.open_file(pa.OSFile(conn_path, 'rb'))   # read, not memory-mapped
    nb = reader.num_record_batches
    # Row count first (one batch at a time), so the key arrays are allocated
    # once, at their exact size, after the memory check.
    rows = sum(reader.get_record_batch(i).num_rows for i in range(nb))
    need = estimate_build_mb(rows)
    log(f'build: {n:,} neurons, {rows:,} rows in {nb} batches; '
        f'estimated peak {need:.0f} MB')
    memory.require(need, 'graph build', limit_mb=max_mem_mb)
    if n * n >= 2**63:
        raise ValueError('pair key would overflow int64')

    keys = np.empty(rows, np.int64)
    counts = np.empty(rows, np.int32)
    at = 0
    for i in range(nb):
        b = reader.get_record_batch(i)
        pre = b['pre_pt_root_id'].to_numpy(zero_copy_only=False)
        post = b['post_pt_root_id'].to_numpy(zero_copy_only=False)
        sc = b['syn_count'].to_numpy(zero_copy_only=False)
        if sc.min() <= 0 or sc.max() >= 2**31:
            raise ValueError(f'batch {i}: syn_count outside 1..2^31-1')
        pi = np.searchsorted(ids64, pre)
        qi = np.searchsorted(ids64, post)
        pi_c = np.minimum(pi, n - 1)
        qi_c = np.minimum(qi, n - 1)
        if not (np.array_equal(ids64[pi_c], pre) and np.array_equal(ids64[qi_c], post)):
            raise ValueError(f'batch {i}: an endpoint is not in the proofread id list')
        m = b.num_rows
        keys[at:at + m] = qi.astype(np.int64) * n + pi     # target-major: row = post
        counts[at:at + m] = sc
        at += m
        if (i + 1) % 64 == 0:
            log(f'  batch {i + 1}/{nb}, rss_anon {tr.mark(f"batch {i + 1}"):.0f} MB')
    del reader
    tr.mark('rows read')

    order = np.argsort(keys, kind='stable')
    keys = keys[order]
    counts = counts[order]
    del order
    tr.mark('sorted')
    starts = np.flatnonzero(np.r_[True, keys[1:] != keys[:-1]])
    summed = np.add.reduceat(counts.astype(np.int64), starts)
    if summed.max() >= 2**31:
        raise ValueError('an aggregated pair count does not fit int32')
    pair_keys = keys[starts]
    del keys, counts
    rows_idx = (pair_keys // n).astype(np.int32)
    indices = (pair_keys % n).astype(np.int32)
    del pair_keys
    indptr = np.zeros(n + 1, np.int64)
    np.cumsum(np.bincount(rows_idx, minlength=n), out=indptr[1:])
    del rows_idx
    syn = summed.astype(np.int32)
    del summed
    tr.mark('aggregated')

    os.makedirs(out_dir, exist_ok=True)
    gpath = os.path.join(out_dir, GRAPH_FILE)
    ipath = os.path.join(out_dir, IDS_FILE)
    np.savez(gpath, indptr=indptr, indices=indices, syn_count=syn)
    np.save(ipath, root_ids)
    e = int(indices.size)
    in_deg = np.diff(indptr)
    out_deg = np.bincount(indices, minlength=n)
    meta = {
        'format': 'CSR, row = postsynaptic (target) index, column = presynaptic (source) index',
        'neurons': n,
        'edges': e,
        'synapses': int(syn.sum(dtype=np.int64)),
        'source_rows': rows,
        'dtypes': {'indptr': 'int64', 'indices': 'int32', 'syn_count': 'int32',
                   'root_ids': 'uint64 (sorted; internal index = position)'},
        'nbytes': {'indptr': indptr.nbytes, 'indices': indices.nbytes,
                   'syn_count': syn.nbytes, 'root_ids': root_ids.nbytes},
        'syn_count_per_edge': {'min': int(syn.min()) if e else 0,
                               'max': int(syn.max()) if e else 0,
                               'mean': round(float(syn.mean()), 3) if e else 0},
        'neurons_without_inputs': int((in_deg == 0).sum()),
        'neurons_without_outputs': int((out_deg == 0).sum()),
        'neurons_without_any_edge': int(((in_deg == 0) & (out_deg == 0)).sum()),
        'aggregation': 'syn_count summed over neuropils per (pre, post); '
                       'neurotransmitter columns not read',
        'dataset': DATASET,
        'inputs': {os.path.basename(conn_path): FILES.get(os.path.basename(conn_path)),
                   os.path.basename(ids_path): FILES.get(os.path.basename(ids_path))},
        'outputs_sha256': {GRAPH_FILE: _sha256(gpath), IDS_FILE: _sha256(ipath)},
        'build_seconds': round(time.time() - t0, 1),
        'build_peak_rss_anon_mb': round(tr.peak_anon, 1),
        'build_memory_checkpoints_mb': tr.notes,
        'build_estimated_peak_mb': round(need, 1),
    }
    with open(os.path.join(out_dir, META_FILE), 'w') as f:
        json.dump(meta, f, indent=2)
    log(f'build: {n:,} neurons, {e:,} edges, {meta["synapses"]:,} synapses; '
        f'peak rss_anon {tr.peak_anon:.0f} MB; wrote {gpath}, {ipath}')
    return meta


class Graph:
    """The loaded graph: CSR arrays plus the original ids. No dense matrix."""

    def __init__(self, indptr, indices, syn_count, root_ids, meta=None):
        self.indptr = indptr
        self.indices = indices
        self.syn_count = syn_count
        self.root_ids = root_ids
        self.meta = meta or {}
        self.n = int(root_ids.size)

    @property
    def edges(self):
        return int(self.indices.size)

    def index_of(self, root_id):
        """Internal index of an original root id (KeyError if absent)."""
        i = int(np.searchsorted(self.root_ids, np.uint64(root_id)))
        if i >= self.n or self.root_ids[i] != np.uint64(root_id):
            raise KeyError(root_id)
        return i

    def root_id(self, index):
        return int(self.root_ids[index])

    def synapses(self, pre_root, post_root):
        """Synapse count of pre -> post (0 if no edge)."""
        q, p = self.index_of(post_root), self.index_of(pre_root)
        a, b = self.indptr[q], self.indptr[q + 1]
        k = np.searchsorted(self.indices[a:b], p)
        return int(self.syn_count[a + k]) if k < b - a and self.indices[a + k] == p else 0

    def successors(self, idx):
        """Targets of source index idx (scans columns: for tests and demos)."""
        rows = np.repeat(np.arange(self.n, dtype=np.int32), np.diff(self.indptr))
        return np.unique(rows[self.indices == idx])

    def matrix(self, dtype=np.float32):
        """scipy.sparse CSR of the synapse counts (row = target)."""
        import scipy.sparse as sp
        # int32 row pointers when they fit: with int64 pointers scipy would
        # widen (copy) the column indices too.
        ptr = self.indptr.astype(np.int32) if self.edges < 2**31 else self.indptr
        return sp.csr_matrix((self.syn_count.astype(dtype), self.indices, ptr),
                             shape=(self.n, self.n), copy=False)


def load(out_dir, max_mem_mb=None):
    meta_path = os.path.join(out_dir, META_FILE)
    with open(meta_path) as f:
        meta = json.load(f)
    need = sum(meta['nbytes'].values()) / 1e6 * 2.2 + 32   # + float32 weights and slack
    memory.require(need, 'loading the graph', limit_mb=max_mem_mb)
    z = np.load(os.path.join(out_dir, GRAPH_FILE))
    g = Graph(z['indptr'], z['indices'], z['syn_count'],
              np.load(os.path.join(out_dir, IDS_FILE)), meta)
    if g.n != meta['neurons'] or g.edges != meta['edges']:
        raise ValueError('graph files do not match their metadata')
    return g
