"""Build and test outside the source tree; persist the exact commands and logs."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--build-root", type=Path, required=True)
    parser.add_argument("--mode", choices=["release", "asan", "tsan"], default="release")
    args = parser.parse_args()
    source = Path(__file__).resolve().parent
    build = args.build_root.resolve() / args.mode
    if source == build or source in build.parents:
        parser.error("choose a build directory outside codes")
    build.mkdir(parents=True, exist_ok=True)
    def tool(name):
        sibling = Path(sys.executable).parent / name
        return shutil.which(name) or (str(sibling) if sibling.exists() else None)
    cmake = tool("cmake")
    ctest = tool("ctest")
    if not cmake or not ctest:
        raise SystemExit("CMake/CTest are required; activate the configured environment")
    configure = [cmake, "-S", str(source), "-B", str(build),
                 "-DCMAKE_BUILD_TYPE=" + ("Release" if args.mode == "release" else "RelWithDebInfo"),
                 "-DPython3_EXECUTABLE=" + sys.executable]
    if args.mode == "asan":
        configure.append("-DIB_SANITIZE=ON")
    elif args.mode == "tsan":
        configure.append("-DIB_TSAN=ON")
    compile_command = [cmake, "--build", str(build), "-j", "4"]
    test = [ctest, "--test-dir", str(build), "--output-on-failure", "-j", "1"]
    if args.mode == "tsan":
        compile_command += ["--target", "test_queue", "publication", "snapshot"]
        test += ["-R", "test_queue|publication|snapshot"]
    records = []
    for label, command in [("configure", configure), ("build", compile_command), ("test", test)]:
        result = subprocess.run(command, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        (build / (label + ".log")).write_text(result.stdout)
        records.append({"step": label, "command": command, "returncode": result.returncode})
        (build / "verification.json").write_text(json.dumps(records, indent=2))
        print(label, result.returncode)
        if result.returncode:
            print(result.stdout)
            raise SystemExit(result.returncode)
    print((build / "test.log").read_text())


if __name__ == "__main__":
    main()
