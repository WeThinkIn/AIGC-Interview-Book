"""Execute each extra C++ or Java solution on the same inputs as its baseline."""

from pathlib import Path
import argparse, json, tempfile
import check_native as native

BASE = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", nargs="+", type=int)
    parser.add_argument("--lang", choices=("cpp", "java", "both"), default="both")
    options = parser.parse_args()
    data = json.loads((BASE / "native_cases.json").read_text())
    idx = json.loads((BASE / "index.json").read_text())
    assert len(data) == len(idx["questions"]) == 100
    assert not options.only or set(map(str, options.only)) <= data.keys()
    jobs = {}
    cases = 0
    for p in idx["questions"]:
        n = p["number"]
        if options.only and n not in options.only:
            continue
        for row in p["entries"]:
            lang = row["language"]
            if (
                lang not in native.SUFFIX
                or options.lang not in ("both", lang)
                or row["file"] == native.SUFFIX[lang]
            ):
                continue
            src = BASE / str(n) / row["file"]
            assert (
                src.parent == BASE / str(n)
                and not src.is_symlink()
                and native.digest(src) == row["source_sha256"]
            )
            assert row["public"] + row["extra"] == len(data[str(n)]["cases"])
            assert (
                native.sha256(native.compact(data[str(n)]).encode()).hexdigest()
                == row["cases_sha256"]
            )
            jobs.setdefault((lang, row["file"]), {})[n] = src
            cases += len(data[str(n)]["cases"])
    for (lang, name), paths in jobs.items():
        numbers = sorted(paths)
        for i in range(0, len(numbers), 16):
            with tempfile.TemporaryDirectory(prefix="hot_variants_") as work:
                native.compile_group(numbers[i : i + 16], data, lang, work, paths)
    print(
        "Additional C++ and Java versions passed",
        sum(map(len, jobs.values())),
        "cases",
        cases,
    )


if __name__ == "__main__":
    main()
