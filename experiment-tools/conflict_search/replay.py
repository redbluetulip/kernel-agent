"""Usage: python -m conflict_search.replay trace.json --policy conflict."""
import argparse
import json
from pathlib import Path
from .core import Search, replay


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("--policy", choices=Search.POLICIES, default="conflict")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    print(json.dumps(replay(json.loads(args.trace.read_text(encoding="utf-8-sig")),
                            args.policy, args.seed), indent=2, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
