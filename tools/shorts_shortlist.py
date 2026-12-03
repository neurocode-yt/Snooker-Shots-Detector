"""Rank saved snooker shots for a human Shorts review."""

import argparse
import json
from pathlib import Path

from snooker_ai.best_shots.shortlist import shortlist as shortlist
from snooker_ai.best_shots.shortlist import shorts_exclusion as shorts_exclusion
from snooker_ai.types import AnalysisResult


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("timeline", type=Path, help="Processed job's timeline.json")
    parser.add_argument("--per-bucket", type=int, default=12, help="Candidates in each bucket")
    parser.add_argument("--output", type=Path, help="Write the JSON shortlist to this path")
    args = parser.parse_args()
    try:
        result = AnalysisResult.model_validate_json(args.timeline.read_bytes())
        output = json.dumps(shortlist(result, args.per_bucket), indent=2, allow_nan=False)
        if args.output:
            args.output.write_text(output + "\n", encoding="utf-8")
    except (OSError, ValueError) as error:
        parser.error(str(error))
    if not args.output:
        print(output)


if __name__ == "__main__":
    main()
