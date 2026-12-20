"""Offline checks for the official CN receipts, source digests and selection rules.

This performs no requests. The check detects internal discrepancies, not the
authenticity of a server response. Open a submission URL to see the live result.
"""

from collections import Counter, defaultdict
from datetime import datetime
from hashlib import sha256
from pathlib import Path
from statistics import median
import json, re

HOME = Path(__file__).resolve().parent
PLAN = "https://leetcode.cn/studyplan/top-100-liked/"
LANG = {"python3": ("python", "py"), "cpp": ("cpp", "cpp"), "java": ("java", "java")}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def display_percent(value):
    for digits in (2, 4, 6, 8):
        shown = f"{value:.{digits}f}"
        if not any(value < n <= float(shown) for n in (50, 90, 100)):
            return shown + "%"
    return str(value) + "%"


def scores(v):
    t, m = v["runtimePercentile"], v["memoryPercentile"]
    assert all(type(x) in (int, float) and 0 <= x <= 100 for x in (t, m))
    return t, m


def verify_native_times(folder, book):
    report = read(folder / "benchmark_native.json")
    assert report["mode"] == "local_only"
    assert (report["warmups"], report["repetitions"]) == (36, 21)
    assert set(report["environment"]) == {"cpp", "java"}
    assert datetime.fromisoformat(report["when"]).tzinfo
    questions = {q["number"]: q for q in book["questions"]}
    cases = set()
    comparisons = 0
    complete = book["summary"]["compared"] == 300
    for test in report["cases"]:
        n, title = test["number"], test["case"]
        assert (n, title) not in cases
        cases.add((n, title))
        assert re.fullmatch("[0-9a-f]{64}", test["fixture_sha256"])
        assert test["languages"] and set(test["languages"]) <= {"cpp", "java"}
        for language in ("cpp", "java"):
            known = [v for v in questions[n]["entries"] if v["language"] == language]
            group = test["languages"].get(language, [])
            if not group:
                assert not complete and len(known) < 2
                continue
            assert 2 <= len(group) == len(known) <= 3
            for r, v in zip(group, known, strict=True):
                assert (r["source"], r["sha256"], r["label"]) == (
                    v["file"],
                    v["source_sha256"],
                    v["label"],
                )
                times = sorted(r["times_ns"])
                assert len(times) == 21 and times[0] > 0
                assert r["q1_us"] == times[5] / 1000
                assert r["median_us"] == times[10] / 1000
                assert r["q3_us"] == times[15] / 1000
                comparisons += 1
    assert report["questions"] == len({n for n, _ in cases})
    assert comparisons == report["timingRows"]
    if complete:
        assert len(cases) == 30 and report["questions"] == 11
    return comparisons


def verify(folder=HOME):
    if not __debug__:
        raise RuntimeError("Run this check without -O")
    book = read(folder / "index.json")
    summary = book["summary"]
    assert book["site"] == "leetcode.cn" and book["source"] == PLAN
    problems = book["questions"]
    examples = read(folder / "examples.json")
    public_examples = read(folder / "python_cases.json")
    samples = read(folder / "benchmark.json")
    assert samples["mode"] == "local_only" and samples["measuredInputs"] == len(
        samples["cases"]
    )
    local = 0
    for test in samples["cases"]:
        d = folder / str(test["number"])
        known = read(d / "verification.json")["entries"]
        assert len(test["candidates"]) >= 2
        for r in test["candidates"]:
            assert len(r["times_ns"]) == 9 and min(r["times_ns"]) > 0
            assert round(median(r["times_ns"]) / 1000, 3) == r["median_us"]
            ordered = sorted(r["times_ns"])
            assert r["q1_us"] == ordered[2] / 1000
            assert r["q3_us"] == ordered[6] / 1000
            assert r["peak_bytes"] >= 0
            assert any(
                v["file"] == r["source"]
                and v["source_sha256"] == r["sha256"]
                and v["language"] == "python3"
                for v in known
            )
            local += 1
    assert local == samples["measuredVersionsByInput"]
    native = verify_native_times(folder, book)
    assert set(examples) == {str(q["number"]) for q in problems}
    assert len(problems) == summary["questions"] == 100
    assert len(set(q["topic"] for q in problems)) == summary["topics"] == 17
    ids = [q["number"] for q in problems]
    assert len(set(ids)) == 100 and set(ids) == {
        int(d.name) for d in folder.iterdir() if d.is_dir() and d.name.isdigit()
    }
    assert len({q["slug"] for q in problems}) == 100
    seen = set()
    values = defaultdict(list)
    totals = Counter()
    lang_counts = Counter()
    details = defaultdict(Counter)
    by_lang = defaultdict(list)
    spare_results = defaultdict(list)
    equal_times, equal_sizes = Counter(), Counter()
    nav = (folder / "README.md").read_text(encoding="utf-8")
    specific = Counter()
    for i, q in enumerate(problems):
        n = q["number"]
        slug = q["slug"]
        home = folder / str(n)
        assert not home.is_symlink()
        assert q["rank"] == i + 1 and q["hot100"] and not q["paid"]
        assert q["approachChoice"] and ("### 如何选解法\n\n" + q["approachChoice"]) in (
            home / "README.md"
        ).read_text(encoding="utf-8")
        assert q == read(home / "verification.json")
        assert q["url"] == f"https://leetcode.cn/problems/{slug}/" and re.fullmatch(
            "[a-z0-9-]+", slug
        )
        assert q["previous"] == (ids[i - 1] if i else None) and q["next"] == (
            ids[i + 1] if i + 1 < len(ids) else None
        )
        assert f"]({n}/README.md)" in nav
        md = (home / "README.md").read_text(encoding="utf-8")
        detail = q["localCheck"]
        script = detail["script"]
        assert detail["unit"] in ("inputs", "operations") and detail["count"] > 0
        assert re.fullmatch(
            "check_(trees|nodes|design|small|ordered|domains)[.]py", script
        )
        assert (folder / script).is_file() and (script == "check_design.py") == (
            detail["unit"] == "operations"
        )
        assert (
            f"[专项测试](../{script})" in md
            and f"python3 -B {script} --only {n}`" in md
        )
        assert f'{detail["count"]:,} ' in md
        specific[detail["unit"]] += detail["count"]
        assert q["inputBounds"] and "**数据范围与要求**　" + q["inputBounds"] in md
        assert q["task"] == md.split("\n\n")[3]
        example = examples[str(n)]
        assert md.count("### 手推一例\n") == 1 and example["explanation"] in md

        def compact(value):
            return json.dumps(value, separators=(",", ":"), ensure_ascii=False)

        for name, value in zip(example["names"], example["args"], strict=True):
            assert f"`{name} = {compact(value)}`" in md
        assert f"{example['label']} `{compact(example['result'])}`" in md
        blocks = re.findall(
            r"^" + chr(96) * 3 + r"(\w+)\n(.*?)^" + chr(96) * 3 + "$",
            md,
            flags=re.S | re.M,
        )
        assert {p.name for p in home.iterdir()} == {
            "README.md",
            "verification.json",
        } | {v["file"] for v in q["entries"]}
        assert (
            len({(v["internal_id"], v["snapshot_sha256"]) for v in q["entries"]}) == 1
        )
        groups = defaultdict(list)
        for (tag, code), v in zip(blocks, q["entries"], strict=True):
            language = v["language"]
            path = home / v["file"]
            assert path.parent == home and path.is_file() and not path.is_symlink()
            assert (
                v["question_id"] == str(n)
                and v["slug"] == slug
                and v["source_url"] == q["url"]
            )
            assert type(v["internal_id"]) == str and v["internal_id"].isdigit()
            assert tag == LANG[language][0] and path.suffix == "." + LANG[language][1]
            assert (
                sha256(path.read_bytes()).hexdigest()
                == v["source_sha256"]
                == sha256(code.encode()).hexdigest()
            ), path
            assert re.fullmatch("[a-f0-9]{64}", v["snapshot_sha256"])
            assert re.fullmatch("[a-f0-9]{64}", v["example_sha256"])
            assert (
                v["samplePassed"]
                == v["sampleTotal"]
                == v["public"]
                == len(public_examples[str(n)]["examples"])
            )
            totals["sampleTests"] += v["sampleTotal"]
            assert (
                v["source_verified"] is True
                and v["local_status"] == "passed"
                and v["public"] > 0
                and v["extra"] > 0
            )
            assert (
                v["official_status"] == "accepted_with_percentiles"
                and v["official_verdict"] == "Accepted"
                and v["check_status"] in ("10", None)
            )
            if v["check_status"] is None:
                assert v["delayedCheckStatus"] in ("10", None)
                assert datetime.fromisoformat(
                    v["recheckedAt"]
                ) > datetime.fromisoformat(v["readback_at"])
            else:
                assert "delayedCheckStatus" not in v and "recheckedAt" not in v
            sid = v["submission_id"]
            assert type(sid) == int and sid > 0 and sid not in seen
            seen.add(sid)
            assert datetime.fromisoformat(v["readback_at"]).tzinfo
            assert v["submission_url"] == q["url"] + f"submissions/{sid}/"
            assert f"]({v['submission_url']})" in md
            cases = int(v["passedTestCaseCnt"])
            assert cases > 0 and cases == int(v["totalTestCaseCnt"])
            assert f"{cases}/{cases}" in md and all(
                display_percent(x) in md for x in scores(v)
            )
            totals["allTests"] += cases
            lang_counts[language] += 1
            groups[language].append(v)
        assert set(groups) == set(LANG) == set(q["selection"])
        totals["comparedAllThree"] += int(all(len(v) >= 2 for v in groups.values()))
        for lang, items in groups.items():
            assert len({v["source_sha256"] for v in items}) == len(items)
            (selected,) = [v for v in items if v["selected"]]
            winner = max(items, key=scores)
            assert (
                selected == winner and selected["file"] == q["selection"][lang]["file"]
            )
            assert f"]({n}/{selected['file']})" in nav
            assert all(
                v["primary"] == (v["selected"] and lang == "python3") for v in items
            )
            s = q["selection"][lang]
            assert s["count"] == s["measured"] == len(items)
            t, m = scores(winner)
            first = scores(items[0])
            values[lang].append((t, m))
            by_lang[lang].append(first)
            tied = sum(scores(v) == (t, m) for v in items) > 1
            trade = m < max(scores(v)[1] for v in items)
            totals["tiedWithMemoryAlternative"] += int(tied and trade)
            compare = len(items) > 1
            space_best = max(items, key=lambda e: scores(e)[::-1])
            spare_results[lang].append(scores(space_best))
            if trade:
                equal_times[lang] += (
                    winner["runtimeDisplay"] == space_best["runtimeDisplay"]
                )
                equal_sizes[lang] += (
                    winner["memoryDisplay"] == space_best["memoryDisplay"]
                )
            if compare:
                assert space_best["file"] == s["memoryChoice"]
                assert s["runtimeGain"] == round(t - first[0], 9)
                assert s["memoryGain"] == round(m - first[1], 9)
                if trade:
                    assert (
                        f'若优先内存，可看[{space_best["label"]}]({space_best["file"]})。'
                        in md
                    )
            assert s["tradeoff"] == trade and s["decided"] == (compare and not tied)
            details[lang].update(
                dict(
                    compared=int(compare),
                    three=int(len(items) > 2),
                    four=int(len(items) == 4),
                    tradeoffs=int(trade),
                    changed=int(winner != items[0]),
                    faster=int(t > first[0]),
                    memoryOnTie=int(t == first[0] and m > first[1]),
                    nondominated=int(compare and not tied and not trade),
                    tied=int(tied),
                    selectedTests=int(selected["totalTestCaseCnt"]),
                )
            )
            totals["selectedReceipts"] += 1
    for lang, rows in values.items():
        assert len(rows) == 100
        s = summary["languages"][lang]
        assert (
            s["questions"]
            == s["timeCount"]
            == s["memoryCount"]
            == s["acceptedQuestions"]
            == 100
        )
        times = [t for t, m in rows]
        assert s["timeMedian"] == median(times)
        assert s["baselineMedian"] == median(t for t, m in by_lang[lang])
        assert s["memoryMedian"] == median(m for t, m in rows)
        spare = spare_results[lang]
        assert len(spare) == 100
        assert s["memoryFirst"] == dict(
            changedFromRuntime=sum(a != b for a, b in zip(rows, spare, strict=True)),
            timeMedian=median(t for t, m in spare),
            memoryMedian=median(m for t, m in spare),
            atLeast90=sum(m >= 90 for t, m in spare),
            equalRuntimeDisplay=equal_times[lang],
            equalMemoryDisplay=equal_sizes[lang],
        )
        assert s["at100"] == times.count(100)
        assert s["atLeast90"] == sum(t >= 90 for t in times)
        assert s["under50"] == sum(t < 50 for t in times)
        for k, v in details[lang].items():
            assert s[k] == v, (lang, k, v, s[k])
            totals[
                {"nondominated": "jointlyBest", "tradeoffs": "traded"}.get(k, k)
            ] += v
    assert (
        summary["acceptedByLanguage"] == dict(lang_counts) == summary["localByLanguage"]
    )
    assert summary["accepted"] == summary["local"] == len(seen)
    assert summary["passedAllThree"] == 100 and totals["selectedReceipts"] == 300
    assert (
        totals["compared"]
        == totals["jointlyBest"]
        + totals["traded"]
        + totals["tied"]
        - totals["tiedWithMemoryAlternative"]
    )
    assert totals["changed"] == totals["faster"] + totals["memoryOnTie"]
    assert specific == dict(inputs=768506, operations=310000)
    for k, v in totals.items():
        if k not in ("three", "four"):
            assert summary[k] == v, k
    return dict(
        questions=len(problems),
        acceptedSources=len(seen),
        selected=totals["selectedReceipts"],
        compared=totals["compared"],
        officialCases=totals["allTests"],
        publicCases=totals["sampleTests"],
        pythonTimingRows=local,
        nativeTimingRows=native,
        specialized=dict(specific),
    )


if __name__ == "__main__":
    print(json.dumps(verify()))
