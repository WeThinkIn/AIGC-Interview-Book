"""Collect raw rounds and medians; run only against a release executable."""
import argparse
import json
import platform
from pathlib import Path
import statistics
import subprocess


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--executable", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    result = subprocess.run([str(args.executable.resolve())], text=True, capture_output=True, check=True)
    (args.output / "raw.jsonl").write_text(result.stdout)
    rows = [json.loads(line) for line in result.stdout.splitlines()]
    summaries = []
    for key in sorted({(r["benchmark"], r["variant"], r["size"]) for r in rows}):
        selected = [r for r in rows if (r["benchmark"], r["variant"], r["size"]) == key
                    and r["round"] >= 0]
        field = "ns_per_op" if "ns_per_op" in selected[0] else "allocations_per_build"
        values = [r[field] for r in selected]
        summaries.append({"benchmark": key[0], "variant": key[1], "size": key[2],
                          "metric": field, "median": statistics.median(values),
                          "minimum": min(values), "maximum": max(values), "rounds": len(values)})
    (args.output / "summary.json").write_text(json.dumps(summaries, indent=2))
    (args.output / "run.json").write_text(json.dumps({
        "platform": platform.platform(), "executable": str(args.executable.resolve()),
        "returncode": result.returncode, "stderr": result.stderr,
        "protocol": "one warmup, seven alternating rounds, seed 20261128; hot copy buffers",
        "scope": "LRU integer keys/values; vector build+scan; memcpy and checked loop have different validation cost",
    }, indent=2))
    print(json.dumps(summaries, indent=2))


if __name__ == "__main__":
    main()
