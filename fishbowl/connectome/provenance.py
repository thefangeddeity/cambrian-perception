"""Where the data comes from. Every value here was read from the published
record (Zenodo 10676866) or the file itself; nothing is assumed."""

DATASET = {
    'name': 'FlyWire FAFB connectome, materialization 783',
    'version': '783.0',
    'record': 'https://zenodo.org/records/10676866',
    'doi': '10.5281/zenodo.10676866',
    'published': '2024-06-02',
    'creator': 'FlyWire Consortium (Princeton University)',
    'license': 'CC BY 4.0',
    'credits': [
        'Dorkenwald et al. 2024 (proofreading, segmentation and root ids)',
        'Buhmann et al. 2021 (synapse detection)',
        'Heinrich et al. 2018 (synaptic cleft segmentation)',
        'Eckstein, Bates et al. 2024 (neurotransmitter prediction)',
    ],
}

URL = 'https://zenodo.org/records/10676866/files/{name}?download=1'

# name -> (bytes, md5) as published on the record. Only these two are fetched;
# flywire_synapses_783.feather (9.5 GB, individual synapses) is deliberately not.
FILES = {
    'proofread_connections_783.feather': (852022274, 'f48f972d262323a102aed49af1396b8a'),
    'proofread_root_ids_783.npy': (1114168, 'e0e6c19732fd8c7a4e39a2d170105421'),
}

# The connections file's schema, verified from its Arrow footer: one row per
# (pre, post, neuropil) with at least one synapse -- NOT aggregated per pair.
CONNECTION_COLUMNS = {
    'pre_pt_root_id': 'int64',
    'post_pt_root_id': 'int64',
    'neuropil': 'string',
    'syn_count': 'int64',
    'gaba_avg': 'double', 'ach_avg': 'double', 'glut_avg': 'double',
    'oct_avg': 'double', 'ser_avg': 'double', 'da_avg': 'double',
}

# Per-neuron annotations (cell classes, sides, nerves, transmitters), pinned
# to release v3.2.0 of flyconnectome/flywire_annotations, root ids of the 783
# release. The repository carries NO license file: used locally, never
# redistributed. Integrity: GitHub's git blob SHA-1 of the file at that tag.
ANNOTATIONS = {
    'name': 'Supplemental_file1_neuron_annotations.tsv',
    'release': 'v3.2.0',
    'url': 'https://raw.githubusercontent.com/flyconnectome/flywire_annotations/'
           'v3.2.0/supplemental_files/Supplemental_file1_neuron_annotations.tsv',
    'repository': 'https://github.com/flyconnectome/flywire_annotations',
    'bytes': 31720298,
    'git_blob_sha1': '02e72f6c8161d3465f77fec0edf96c5d98027a9e',
    'license': 'none stated in the repository; not redistributed',
    'cite': ['Schlegel et al. 2024, Nature, 10.1038/s41586-024-07686-5',
             'Dorkenwald et al. 2024, Nature, 10.1038/s41586-024-07558-y',
             'Matsliah et al. 2024, Nature, 10.1038/s41586-024-07981-1',
             'Berg et al. 2026, Cell, 10.1016/j.cell.2026.08.015',
             'Tastekin et al. 2026, Cell, 10.1016/j.cell.2026.08.016'],
}

NT_COLUMNS = ('gaba_avg', 'ach_avg', 'glut_avg', 'oct_avg', 'ser_avg', 'da_avg')
