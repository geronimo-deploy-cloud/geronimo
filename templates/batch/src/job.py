"""Batch job entrypoint for {{name}}."""

import argparse
from datetime import datetime, timezone
import json
import sys


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for the batch job."""
    parser = argparse.ArgumentParser(description="Run the {{name}} batch job.")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate configuration and emit a structured summary without side effects.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Execute the batch job and emit structured JSON logs to stdout."""
    args = parse_args(argv)
    record = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "level": "INFO",
        "event": "batch_job_complete",
        "job": "{{name}}",
        "dry_run": args.dry_run,
        "status": "ok",
    }
    print(json.dumps(record), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
