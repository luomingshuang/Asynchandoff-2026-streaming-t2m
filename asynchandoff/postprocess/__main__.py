"""Apply output postprocessing to an existing native NPY or motion trace NPZ."""

import argparse
import json
from pathlib import Path
import numpy as np
from .io import add_arguments, preflight, export_processed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    add_arguments(parser)
    args = parser.parse_args()
    args.output = args.input
    preflight(args, parser)
    loaded = np.load(args.input, allow_pickle=False)
    if isinstance(loaded, np.lib.npyio.NpzFile):
        with loaded:
            arrays = {key: loaded[key] for key in loaded.files}
    else:
        arrays = {"joints" if loaded.ndim == 3 else "features": loaded}
    print(json.dumps(export_processed(args.input, arrays, args), indent=2))


if __name__ == "__main__":
    main()
