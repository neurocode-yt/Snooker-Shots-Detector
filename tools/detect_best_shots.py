"""Find standout strokes in a processed match without starting an export."""

import argparse
import json
from pathlib import Path

from snooker_ai.best_shots.detector import detect_best_shots
from snooker_ai.types import AnalysisResult


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("timeline", type=Path, help="Processed job's timeline.json")
    parser.add_argument("--limit", type=int, default=5, help="Maximum suggested shots")
    parser.add_argument("--output", type=Path, help="Write the JSON result to this path")
    args = parser.parse_args()
    if args.limit < 1:
        parser.error("--limit must be positive")

    try:
        result = AnalysisResult.model_validate_json(args.timeline.read_bytes())
        detected = detect_best_shots(result)
        detected["shots"] = detected["shots"][: args.limit]
        output = json.dumps(detected, indent=2, allow_nan=False)
        if args.output:
            args.output.write_text(output + "\n", encoding="utf-8")
        else:
            print(output)
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
