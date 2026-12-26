"""Map manuscript items to experiment families, independent of local storage."""

import json
from pathlib import Path

FAMILIES = {
    "online": "T01 T02 T05 T06 T07 T08 T09 T10 T11 T25 F01 F02",
    "likelihood": "T03 T14 T15 T16 T17",
    "readout": "T04",
    "controls": "T12 T13 T18 T19 T24 T26 T39",
    "probes": "T20 T21 T22 T23",
    "datasets": "T27 T28 T51",
    "position": "T29 T30 T31 T32 T38 F03",
    "mechanism": "T33 T34 T35 F04",
    "objectives": "T36 T37 F05",
    "style": "T40 T41",
    "baselines": "T42 T43 T44 T45",
    "audit": "T46 T47",
    "qwen3": "T48 T49 T50",
}


def export_catalog(out):
    with Path(out).open("x", encoding="utf-8") as fp:
        json.dump({name: ids.split() for name, ids in FAMILIES.items()}, fp, indent=2)
        fp.write("\n")


def run(args):
    export_catalog(args.out)
