"""Per-neuron annotations (flywire_annotations v3.2.0) joined to the graph's
neurons by root id. Read with pyarrow's CSV reader as strings, except root_id;
nothing here is guessed -- a column that is empty stays empty."""
import json
import os
from collections import Counter

import numpy as np
import pyarrow.csv as pacsv
import pyarrow as pa

from .provenance import ANNOTATIONS

KEEP = ('root_id', 'flow', 'super_class', 'cell_class', 'cell_sub_class', 'cell_type',
        'side', 'nerve', 'top_nt', 'top_nt_conf', 'known_nt')


def read(raw_dir):
    path = os.path.join(raw_dir, ANNOTATIONS['name'])
    types = {c: pa.string() for c in KEEP}
    types['root_id'] = pa.int64()
    t = pacsv.read_csv(path, parse_options=pacsv.ParseOptions(delimiter='\t'),
                       convert_options=pacsv.ConvertOptions(include_columns=list(KEEP),
                                                            column_types=types,
                                                            strings_can_be_null=True))
    return t


def table_for_graph(raw_dir, root_ids):
    """Annotation columns aligned to the graph's internal indices ('' if none)."""
    t = read(raw_dir)
    rid = t['root_id'].to_numpy(zero_copy_only=False)
    ids64 = root_ids.astype(np.int64)
    pos = np.searchsorted(ids64, rid)
    ok = (pos < ids64.size) & (ids64[np.minimum(pos, ids64.size - 1)] == rid)
    out = {}
    for c in KEEP[1:]:
        col = np.array([v if v is not None else '' for v in t[c].to_pylist()], dtype=object)
        a = np.full(ids64.size, '', dtype=object)
        a[pos[ok]] = col[ok]
        out[c] = a
    return out, int(ok.sum()), int((~ok).sum())


def inspect(raw_dir, meta_dir, root_ids):
    t = read(raw_dir)
    rid = t['root_id'].to_numpy(zero_copy_only=False)
    ids64 = root_ids.astype(np.int64)
    rep = {'release': ANNOTATIONS['release'], 'rows': t.num_rows,
           'columns_read': list(KEEP),
           'unique_root_ids': int(np.unique(rid).size),
           'root_ids_in_graph': int(np.isin(rid, ids64).sum()),
           'graph_neurons_without_annotation': int((~np.isin(ids64, rid)).sum())}
    for c in ('flow', 'super_class', 'top_nt', 'side'):
        rep[c] = Counter(v or '' for v in t[c].to_pylist()).most_common()
    sc = t['super_class'].to_pylist()
    cc = t['cell_class'].to_pylist()
    nerve = t['nerve'].to_pylist()
    for s in ('sensory', 'descending', 'motor', 'ascending', 'visual_projection'):
        rep[f'cell_class_in_{s}'] = Counter(cc[i] or '' for i in range(len(sc)) if sc[i] == s).most_common(25)
    rep['nerve_in_sensory'] = Counter(nerve[i] or '' for i in range(len(sc)) if sc[i] == 'sensory').most_common()
    os.makedirs(meta_dir, exist_ok=True)
    out = os.path.join(meta_dir, 'annotations_inspection.json')
    with open(out, 'w') as f:
        json.dump(rep, f, indent=1)
    return rep, out
