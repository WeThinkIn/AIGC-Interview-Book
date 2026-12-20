"""Export verified Hot 100 sources locally, preserving official source bytes.

No network, compiler, credentials or third-party libraries are required.
"""

import argparse
import csv
from datetime import datetime
from hashlib import sha256
import io
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED

from check_receipts import verify, read, scores

BASE = Path(__file__).resolve().parent
LANGS = {
    "python3": ("Python3", "solution.py"),
    "cpp": ("C++", "solution.cpp"),
    "java": ("Java", "Solution.java"),
}
DESIGN = {146: "LRUCache", 155: "MinStack", 208: "Trie", 295: "MedianFinder"}
HEADERS = (
    "题单顺序",
    "题号",
    "题名",
    "主题",
    "难度",
    "语言",
    "选择",
    "源码",
    "官网时间击败率",
    "官网内存击败率",
    "运行时间",
    "内存",
    "通过用例",
    "原题",
    "提交详情",
    "SHA-256",
)
LABELS = {"runtime": "时间优先", "memory": "内存优先", "both": "时间与内存"}


def choose(q, language, priority):
    entries = [v for v in q["entries"] if v["language"] == language]
    fastest = max(entries, key=scores)
    smallest = max(entries, key=lambda v: scores(v)[::-1])
    selected = q["selection"][language]
    assert fastest["file"] == selected["file"]
    assert smallest["file"] == selected.get("memoryChoice", fastest["file"])
    assert fastest["selected"] and (smallest != fastest) == selected["tradeoff"]
    if priority == "memory":
        yield "内存优先", smallest
    else:
        yield "时间优先", fastest
        if priority == "both" and smallest != fastest:
            yield "内存备选", smallest


def name_for(q, lang, role):
    directory, filename = LANGS[lang]
    n = q["number"]
    if lang == "java" and n in DESIGN:
        filename = DESIGN[n] + ".java"
    assert re.fullmatch(r"[a-z0-9-]+", q["slug"])
    return f"{role}/{directory}/{n:04d}-{q['slug']}/{filename}"


def contents(base, languages, priority):
    proof = verify(base)
    index = read(base / "index.json")
    assert proof["selected"] == 300 and len(index["questions"]) == 100
    data = {}
    listing = []
    lines = []
    alternates = 0
    api = read(base / "python_cases.json")
    for q in index["questions"]:
        n = q["number"]
        links = []
        for lang in languages:
            for role, item in choose(q, lang, priority):
                raw = (base / str(n) / item["file"]).read_bytes()
                assert sha256(raw).hexdigest() == item["source_sha256"]
                assert item["official_verdict"] == "Accepted"
                klass = api[str(n)]["class"]
                assert klass == DESIGN.get(n, "Solution")
                assert re.search(r"\bclass\s+" + klass + r"\b", raw.decode("utf-8"))
                path = name_for(q, lang, role)
                assert path not in data and path.endswith(LANGS[lang][1].split(".")[-1])
                data[path] = raw
                if role == "内存备选":
                    alternates += 1
                label = LANGS[lang][0] + (" 内存优先" if role == "内存备选" else "")
                links.append(f"[{label}]({path})")
                listing.append(
                    [
                        q["rank"],
                        n,
                        q["title"],
                        q["topic"],
                        q["level"],
                        lang,
                        role,
                        path,
                        *(f"{x:.4f}%" for x in scores(item)),
                        item["runtimeDisplay"],
                        item["memoryDisplay"],
                        item["totalTestCaseCnt"],
                        q["url"],
                        item["submission_url"],
                        item["source_sha256"],
                    ]
                )
        lines.append(
            f"| {q['rank']} | [{n}. {q['title']}]({q['url']}) | {q['topic']} | {' · '.join(links)} |"
        )
    assert len(data) == len(listing) == len(languages) * 100 + alternates
    text = io.StringIO(newline="")
    writer = csv.writer(text)
    writer.writerow(HEADERS)
    writer.writerows(listing)
    data["成绩与源码.csv"] = text.getvalue().encode("utf-8-sig")
    message = {
        "both": f"主目录按时间击败率选出 {len(languages)*100} 份源码。另有 {alternates} 组存在时间与内存取舍，内存击败率最高的文件收在「内存备选」目录。若两种排序选中了同一份文件，只保留一份。",
        "runtime": "每题每种语言选取时间击败率最高的版本，时间相同再比较内存击败率。",
        "memory": "每题每种语言选取内存击败率最高的版本，内存相同再比较时间击败率。",
    }[priority]
    intro = f"""# 力扣中国站 Hot 100 推荐源码

[中国站官方题单]({index['source']}) · [成绩与源码清单](成绩与源码.csv)

本包覆盖 100 题，共 {len(listing)} 份通过的源码。{message}两项成绩都相同时，按书稿中的先后顺序选取。截止时间为 {index['asOf']}。击败率会随评测变化，不能据此证明全局最优。

每个文件保留官网实测时的源码。可在对应题目的同语言编辑器中使用，链表、树节点等类型由题目环境提供。Java 文件按入口类命名。CSV 列出每份文件对应的原题、实测用例数、提交链接与 SHA-256 摘要，查看提交详情可能需要登录。

| 顺序 | 题目 | 主题 | 源码 |
| --- | --- | --- | --- |
"""
    data["README.md"] = (intro + "\n".join(lines) + "\n").encode("utf-8")
    return data, dict(
        questions=100,
        priority=priority,
        languages=languages,
        selected=len(languages) * 100,
        additionalMemoryChoices=alternates,
        sources=len(listing),
        asOf=index["asOf"],
    )


def audit_archive(archive, data):
    with ZipFile(archive) as bundle:
        assert bundle.testzip() is None
        assert len(bundle.namelist()) == len(data) == len(set(bundle.namelist()))
        assert set(bundle.namelist()) == {"Hot100/" + name for name in data}
        for name, raw in data.items():
            assert raw == bundle.read("Hot100/" + name)
        f = io.StringIO(bundle.read("Hot100/成绩与源码.csv").decode("utf-8-sig"))
        table = list(csv.reader(f))
        assert tuple(table[0]) == HEADERS
        assert (
            len(table) == len(data) - 1
            and len(set(r[7] for r in table[1:])) == len(table) - 1
        )
        assert {r[7] for r in table[1:]} == set(data) - {"README.md", "成绩与源码.csv"}
        for row in table[1:]:
            assert len(row) == len(HEADERS)
            assert row[-1] == sha256(data[row[7]]).hexdigest()
            assert row[-2].startswith(row[-3] + "submissions/") and row[-2].endswith(
                "/"
            )
            assert "](" + row[7] + ")" in data["README.md"].decode("utf-8")


def export(base, output, languages, priority, overwrite=False):
    assert (
        __debug__ and priority in LABELS and languages and set(languages) <= set(LANGS)
    )
    assert len(languages) == len(set(languages))
    assert output.suffix == ".zip" and not output.is_symlink()
    if output.exists() and not overwrite:
        raise FileExistsError(f"{output} already exists. Choose a new output name.")
    assert not output.resolve().is_relative_to(
        base.resolve()
    ), "Write the archive outside the source book."
    data, stats = contents(base, languages, priority)
    stamp = datetime.strptime(stats["asOf"][:16], "%Y-%m-%d %H:%M").timetuple()[:6]
    output.parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=output.parent, prefix="lc_export_") as d:
        tmp = Path(d) / "choices.zip"
        with ZipFile(tmp, "w", compression=ZIP_DEFLATED, compresslevel=9) as bundle:
            for name, raw in sorted(data.items()):
                info = ZipInfo("Hot100/" + name, stamp)
                info.compress_type = ZIP_DEFLATED
                info.external_attr = 0o100644 << 16
                bundle.writestr(info, raw, compresslevel=9)
        audit_archive(tmp, data)
        if overwrite:
            tmp.replace(output)
        else:
            with output.open("xb") as out:
                out.write(tmp.read_bytes())
    audit_archive(output, data)
    return dict(
        **stats,
        file=output.name,
        sha256=sha256(output.read_bytes()).hexdigest(),
        bytes=output.stat().st_size,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--lang", choices=tuple(LANGS), nargs="+", default=list(LANGS))
    p.add_argument("--priority", choices=tuple(LABELS), default="both")
    p.add_argument("--output", type=Path, default=BASE.parent / "Hot100-推荐源码.zip")
    args = p.parse_args()
    print(
        json.dumps(
            export(BASE, args.output, args.lang, args.priority), ensure_ascii=False
        )
    )
