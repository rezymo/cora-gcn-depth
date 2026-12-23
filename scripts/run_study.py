"""Run notebook cells in order. Smoke runs write only to reports/smoke."""

import argparse
import json
from pathlib import Path
import os


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Use two seeds and two epochs. No scientific interpretation.",
    )
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    os.chdir(root)
    os.environ["MPLBACKEND"] = "Agg"
    notebook = json.loads((root / "notebooks/depth_study.ipynb").read_text())
    scope = {"__name__": "__main__", "display": print, "SMOKE_RUN": args.smoke}
    for cell in notebook["cells"]:
        if cell["cell_type"] != "code":
            continue
        code = "".join(cell["source"])
        print(cell["id"], flush=True)
        exec(compile(code, cell["id"], "exec"), scope)
        scope["plt"].close("all")


if __name__ == "__main__":
    main()
