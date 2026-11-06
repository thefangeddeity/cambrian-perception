"""The fly connectome a ConnectomeBrain runs on: fetch, check, build.

    python tools/connectome.py download   # 885 MB: FlyWire v783 (Zenodo) + annotations v3.2.0, verified
    python tools/connectome.py inspect    # stage-1 report -> data/connectome/metadata/
    python tools/connectome.py build      # graph, then the signed substrate -> data/connectome/substrate/

Nothing runs without a subcommand. Data lives in data/connectome/ (not in
git); CAMBRIAN_CONNECTOME_DIR points brains at another substrate directory.
Founders get a connectome brain when CAMBRIAN_BRAIN=connectome.
"""
from __future__ import annotations

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
DATA = os.path.join(ROOT, "data", "connectome")
RAW, PROC, META, SUB = (os.path.join(DATA, d) for d in ("raw", "processed", "metadata", "substrate"))


def main(argv: list[str]) -> int:
    if not argv or argv[0] in ("-h", "--help"):
        print(__doc__)
        return 0
    for verb in argv:
        if verb == "download":
            from fishbowl.connectome.acquire import download
            if not download(RAW, META):
                return 1
        elif verb == "inspect":
            from fishbowl.connectome.inspect_data import inspect
            inspect(RAW, META)
        elif verb == "build":
            from fishbowl.connectome import graph, substrate
            graph.build(os.path.join(RAW, "proofread_connections_783.feather"),
                        os.path.join(RAW, "proofread_root_ids_783.npy"), PROC)
            substrate.build(PROC, RAW, SUB)
        else:
            print(f"unknown: {verb}\n{__doc__}", file=sys.stderr)
            return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
