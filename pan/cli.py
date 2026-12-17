"""`pan` command-line interface.

    pan rollout [options]                  roll out PAN (see `pan rollout --help`)
    pan inspect-checkpoint PATH [--sha256] check a checkpoint's components, no GPU needed
"""

import argparse
import json
import sys


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] in ("-h", "--help"):
        print(__doc__.strip())
        return 0
    command, rest = argv[0], argv[1:]

    if command == "rollout":
        # Imported lazily: loads torch, xfuser and the model code.
        from .inference import run

        run(rest)
        return 0

    if command == "inspect-checkpoint":
        from .checkpoint import format_report, inspect_checkpoint

        parser = argparse.ArgumentParser(prog="pan inspect-checkpoint")
        parser.add_argument("checkpoint", help="checkpoint directory (config.json + model.safetensors)")
        parser.add_argument("--sha256", action="store_true", help="also hash the weight files (slow)")
        parser.add_argument("--json", action="store_true", help="print the report as JSON")
        args = parser.parse_args(rest)
        report = inspect_checkpoint(args.checkpoint, with_sha256=args.sha256)
        print(json.dumps(report, indent=2) if args.json else format_report(report))
        return 0 if report["ok"] else 1

    print(f"Unknown command {command!r}.\n\n{__doc__.strip()}", file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main())
