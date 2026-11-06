"""Stage 1: inspect the real connections file, one record batch at a time.

Reads only pre_pt_root_id, post_pt_root_id, neuropil and syn_count for the
counts; the neurotransmitter columns are checked for nulls and range, batch
by batch, and never held whole. Two passes: the first finds every neuron id
at either end (a neuron may appear only as a target), the second keys rows to
compact indices to find duplicates and unique pairs."""
import json
import os
import resource
import time

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.ipc as ipc

from .provenance import CONNECTION_COLUMNS, NT_COLUMNS


def _rss_mb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def _batches(path):
    src = pa.memory_map(path, 'r')
    r = ipc.open_file(src)
    return r, r.num_record_batches


def inspect(raw_dir, meta_dir):
    conn = os.path.join(raw_dir, 'proofread_connections_783.feather')
    ids_path = os.path.join(raw_dir, 'proofread_root_ids_783.npy')
    t0 = time.time()
    rep = {}

    r, nb = _batches(conn)
    schema = {f.name: str(f.type) for f in r.schema}
    rep['schema'] = schema
    rep['schema_matches_published'] = schema == CONNECTION_COLUMNS
    rep['record_batches'] = nb

    proof = np.load(ids_path)
    rep['proofread_ids'] = {'dtype': str(proof.dtype), 'count': int(proof.size),
                            'unique': int(np.unique(proof).size),
                            'max_fits_int64': bool(proof.max() < 2**63)}
    # Compare as int64, like the connection columns. Mixing uint64 with int64
    # makes NumPy compare as float64, which cannot tell ids of ~7e17 apart.
    proof = proof.astype(np.int64)

    # ---- pass 1: every endpoint id, row count, counts, basic validity ----
    print(f'pass 1 of 2: {nb} batches', flush=True)
    rows = 0
    syn_total = 0
    syn_min, syn_max = None, None
    bad_counts = 0
    null_ids = 0
    nonpos_ids = 0
    self_rows = 0
    self_syn = 0
    nt_null = 0
    nt_out_of_range = 0
    neuropils = {}
    src_u, dst_u = [], []
    for i in range(nb):
        b = r.get_record_batch(i)
        rows += b.num_rows
        pre, post, sc = b['pre_pt_root_id'], b['post_pt_root_id'], b['syn_count']
        null_ids += pre.null_count + post.null_count
        pre_np = pre.to_numpy(zero_copy_only=False)
        post_np = post.to_numpy(zero_copy_only=False)
        sc_np = sc.to_numpy(zero_copy_only=False)
        nonpos_ids += int((pre_np <= 0).sum() + (post_np <= 0).sum())
        bad_counts += int((sc_np <= 0).sum()) + sc.null_count
        syn_total += int(sc_np.sum())
        lo, hi = int(sc_np.min()), int(sc_np.max())
        syn_min = lo if syn_min is None else min(syn_min, lo)
        syn_max = hi if syn_max is None else max(syn_max, hi)
        same = pre_np == post_np
        self_rows += int(same.sum())
        self_syn += int(sc_np[same].sum())
        for name, cnt in zip(*np.unique(b['neuropil'].to_numpy(zero_copy_only=False),
                                        return_counts=True)):
            neuropils[name] = neuropils.get(name, 0) + int(cnt)
        for c in NT_COLUMNS:
            col = b[c]
            nt_null += col.null_count
            mm = pc.min_max(col)
            if mm['min'].as_py() is not None and (mm['min'].as_py() < 0 or mm['max'].as_py() > 1):
                nt_out_of_range += 1
        src_u.append(np.unique(pre_np))
        dst_u.append(np.unique(post_np))
        if (i + 1) % 50 == 0:
            print(f'  {i + 1}/{nb}  rows {rows:,}  max rss {_rss_mb():.0f} MB', flush=True)
    sources = np.unique(np.concatenate(src_u)); del src_u
    targets = np.unique(np.concatenate(dst_u)); del dst_u
    universe = np.union1d(sources, targets)

    rep['rows'] = rows
    rep['distinct_sources'] = int(sources.size)
    rep['distinct_targets'] = int(targets.size)
    rep['distinct_ids_either_end'] = int(universe.size)
    rep['ids_only_as_target'] = int(np.setdiff1d(targets, sources, assume_unique=True).size)
    rep['ids_only_as_source'] = int(np.setdiff1d(sources, targets, assume_unique=True).size)
    rep['endpoint_ids_not_in_proofread_list'] = int(np.setdiff1d(universe, proof).size)
    rep['proofread_ids_with_no_connection'] = int(np.setdiff1d(proof, universe).size)
    rep['null_ids'] = int(null_ids)
    rep['nonpositive_ids'] = nonpos_ids
    rep['syn_count'] = {'total_synapses': syn_total, 'min': syn_min, 'max': syn_max,
                        'zero_negative_or_null_rows': bad_counts}
    rep['self_connection_rows'] = self_rows
    rep['self_connection_synapses'] = self_syn
    rep['neuropils'] = {'distinct': len(neuropils),
                        'largest': sorted(neuropils.items(), key=lambda kv: -kv[1])[:8]}
    rep['nt_columns'] = {'nulls': int(nt_null), 'batches_with_values_outside_0_1': nt_out_of_range}

    # ---- pass 2: duplicate (pre, post, neuropil) rows and unique pairs ----
    n = universe.size
    np_names = sorted(neuropils)
    np_code = {k: j for j, k in enumerate(np_names)}
    k = len(np_names)
    assert n * n * k < 2**63, 'pair x neuropil key would overflow int64'
    est = rows * 8 * 2 * 2 / 1e6
    print(f'pass 2 of 2: keying {rows:,} rows (est. peak {est:.0f} MB for keys + sort)', flush=True)
    pair_keys = np.empty(rows, np.int64)
    trip_keys = np.empty(rows, np.int64)
    at = 0
    for i in range(nb):
        b = r.get_record_batch(i)
        pi = np.searchsorted(universe, b['pre_pt_root_id'].to_numpy(zero_copy_only=False))
        qi = np.searchsorted(universe, b['post_pt_root_id'].to_numpy(zero_copy_only=False))
        codes = np.fromiter((np_code[s] for s in b['neuropil'].to_pylist()), np.int64, b.num_rows)
        key = pi.astype(np.int64) * n + qi
        pair_keys[at:at + b.num_rows] = key
        trip_keys[at:at + b.num_rows] = key * k + codes
        at += b.num_rows
    trip_keys.sort()
    rep['duplicate_pre_post_neuropil_rows'] = int((trip_keys[1:] == trip_keys[:-1]).sum())
    del trip_keys
    pair_keys.sort()
    uniq_pairs = int(1 + (pair_keys[1:] != pair_keys[:-1]).sum())
    rep['unique_neuron_pairs'] = uniq_pairs
    rep['rows_per_pair_mean'] = round(rows / uniq_pairs, 3)
    del pair_keys

    rep['seconds'] = round(time.time() - t0, 1)
    rep['peak_rss_mb'] = round(_rss_mb(), 1)
    os.makedirs(meta_dir, exist_ok=True)
    out = os.path.join(meta_dir, 'inspection_783.json')
    with open(out, 'w') as f:
        json.dump(rep, f, indent=2)
    print(json.dumps(rep, indent=2))
    print(f'report written to {out}')
    return rep
