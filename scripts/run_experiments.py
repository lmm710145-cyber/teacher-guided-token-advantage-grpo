"""Expand and execute a controlled multi-seed suite serially."""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from training.experiments import execute


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--spec", required=True, help="Suite JSON; config paths use repository root"
    )
    parser.add_argument("--output", required=True)
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate assets and write plan/configs without starting training",
    )
    args = parser.parse_args()
    plan = execute(
        json.loads(Path(args.spec).read_text()), args.output, dry_run=args.dry_run
    )
    print(
        json.dumps(
            dict(
                jobs=len(plan["jobs"]),
                dry_run=args.dry_run,
                output=str(Path(args.output).resolve()),
            )
        )
    )


if __name__ == "__main__":
    main()
