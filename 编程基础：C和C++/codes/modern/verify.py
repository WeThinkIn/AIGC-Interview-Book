"""Compile and execute every modern example using an explicitly selected driver."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

CASES = [
    ("arena", "c++", "c++17", ".cpp"),
    ("views", "c++", "c++20", ".cpp"),
    ("cancellation", "c++", "c++20", ".cpp"),
    ("coroutine", "c++", "c++20", ".cpp"),
    ("expected_parse", "c++", "c++23", ".cpp"),
    ("tensor_view", "c++", "c++23", ".cpp"),
    ("checked_c23", "cc", "c23", ".c"),
]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--zig", action="store_true", help="use installed ziglang Python package")
    parser.add_argument("--cxx", default="c++")
    parser.add_argument("--cc", default="cc")
    args = parser.parse_args()
    base = Path(__file__).resolve().parent.parent
    output = args.output.resolve()
    if output == base or base in output.parents:
        parser.error("output must be outside codes")
    output.mkdir(parents=True, exist_ok=True)
    records = []
    for name, driver, standard, suffix in CASES:
        command = ([sys.executable, "-m", "ziglang", driver] if args.zig else
                   [args.cxx if driver == "c++" else args.cc])
        command += ["-std=" + standard, "-O2", "-Wall", "-Wextra", "-Wpedantic", "-Werror",
                    "-I" + str(base / "include"), "-I" + str(base / "tests")]
        if driver == "c++":
            command.append("-pthread")
            if args.zig:
                # Zig 0.15.2's libc++ compatibility macro conflicts with C++23 unexpected.
                command.append("-U_LIBCPP_ENABLE_CXX17_REMOVED_UNEXPECTED_FUNCTIONS")
        command += [str(base / "modern" / (name + suffix)), "-o", str(output / name)]
        result = subprocess.run(command, text=True, capture_output=True, timeout=600)
        record = {"name": name, "command": command, "compile_returncode": result.returncode,
                  "compile_output": result.stdout + result.stderr}
        if result.returncode == 0:
            run = subprocess.run([str(output / name)], text=True, capture_output=True, timeout=30)
            record.update(run_returncode=run.returncode, run_output=run.stdout + run.stderr)
        records.append(record)
        (output / "verification.json").write_text(json.dumps(records, indent=2))
        print(name, record["compile_returncode"], record.get("run_returncode"), flush=True)
    if any(r["compile_returncode"] or r.get("run_returncode", 1) for r in records):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
