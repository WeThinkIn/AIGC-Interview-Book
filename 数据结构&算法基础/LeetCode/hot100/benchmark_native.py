"""Replay C++ and Java algorithms on the same eleven array tasks as benchmark.py.

The result is local elapsed time, not a judge score. Each input is prepared
outside the timed call, the outputs are checked against independent oracles,
and no run-time credentials or connections are used.
"""

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
from hashlib import sha256
import json
import os
from pathlib import Path
import platform
import re
import statistics
import struct
import subprocess
import tempfile

import benchmark

BASE = Path(__file__).resolve().parent
METHOD = {
    42: "trap",
    84: "largestRectangleArea",
    287: "findDuplicate",
    41: "firstMissingPositive",
    128: "longestConsecutive",
    169: "majorityElement",
    189: "rotate",
    238: "productExceptSelf",
    239: "maxSlidingWindow",
    283: "moveZeroes",
    739: "dailyTemperatures",
}
SCALAR = {41, 42, 84, 128, 169, 287}
INPLACE = {189, 283}
WARMUP = 36
SAMPLES = 21


def reference(n, a, k):
    if n == 42:
        from itertools import accumulate

        left = list(accumulate(a, max))
        right = list(accumulate(reversed(a), max))[::-1]
        return [sum(min(x, y) - z for x, y, z in zip(left, right, a))]
    if n == 84:
        # Enable columns in descending order, joining contiguous active runs.
        length = [0] * (len(a) + 2)
        best = 0
        for idx in sorted(range(len(a)), key=a.__getitem__, reverse=True):
            i = idx + 1
            left, right = length[i - 1], length[i + 1]
            width = left + 1 + right
            length[i - left] = length[i + right] = width
            best = max(best, width * a[idx])
        return [best]
    if n == 287:
        (value,) = [x for x, count in Counter(a).items() if count > 1]
        return [value]
    if n == 41:
        unique = set(a)
        return [next(i for i in range(1, len(a) + 2) if i not in unique)]
    if n == 128:
        prev = None
        run = best = 0
        for value in sorted(set(a)):
            run = run + 1 if prev is not None and value == prev + 1 else 1
            prev = value
            best = max(run, best)
        return [best]
    if n == 169:
        v, c = Counter(a).most_common(1)[0]
        assert c * 2 > len(a)
        return [v]
    if n == 189:
        return [a[(i - k) % len(a)] for i in range(len(a))]
    if n == 238:
        # Two independent cumulative-product arrays, with no divisions.
        left = [1] * (len(a) + 1)
        right = left.copy()
        for i, x in enumerate(a):
            left[i + 1] = left[i] * x
        for i in range(len(a) - 1, -1, -1):
            right[i] = right[i + 1] * a[i]
        return [left[i] * right[i + 1] for i in range(len(a))]
    if n == 239:
        assert 1 <= k <= len(a)
        return [max(a[start : start + k]) for start in range(len(a) - k + 1)]
    if n == 283:
        return sorted(a, key=lambda x: x == 0)
    if n == 739:
        # Only three temperature distributions are used. Track each value's
        # next occurrence explicitly without relying on either official method.
        nxt = {}
        result = [0] * len(a)
        for i in range(len(a) - 1, -1, -1):
            t = a[i]
            after = min((pos for x, pos in nxt.items() if x > t), default=i)
            result[i] = after - i
            nxt[t] = i
        return result
    raise KeyError(n)


def inputs(only):
    for n, title, make in benchmark.cases():
        if n not in only:
            continue
        args, validate = make()
        values = list(args[0])
        k = args[1] if len(args) > 1 else 0
        expected = reference(n, values, k)
        if n in INPLACE:
            args[0][:] = expected
            assert validate(None)
        else:
            assert validate(expected[0] if n in SCALAR else expected)
        row = [n, k, len(values), len(expected), *values, *expected]
        binary = struct.pack(">" + str(len(row)) + "i", *row)
        yield n, title, binary


def wrapper(n, index, source, java):
    q = f"Q{n}v{index}"
    if java:
        source = re.sub(r"(?m)^import .*;\s*", "", source)
        source = re.sub(r"(?m)^(?:public )?(?:final )?class ", "static class ", source)
    block = ("static class " if java else "namespace ") + q + "{\n" + source + "\n"
    if java:
        block += "static long time(int[] original,int k,int[] expected){int[] a=original.clone();Solution solver=new Solution();long start=System.nanoTime();\n"
    else:
        block += "long long time(const vector<int>& original,int k,const vector<int>& expected){auto a=original;Solution solver;auto start=chrono::steady_clock::now();\n"
    method = METHOD[n]
    if n not in INPLACE:
        block += ("var " if java else "auto ") + "result="
    block += "solver." + method + "(a" + (",k" if n in (189, 239) else "") + ");\n"
    block += (
        "long elapsed=System.nanoTime()-start;"
        if java
        else "long long elapsed=chrono::duration_cast<chrono::nanoseconds>(chrono::steady_clock::now()-start).count();"
    )
    if n in SCALAR:
        valid = "result==expected[0]"
        if n == 287:
            valid += "&&Arrays.equals(a,original)" if java else "&&a==original"
    else:
        v = "a" if n in INPLACE else "result"
        valid = f"Arrays.equals({v},expected)" if java else f"{v}==expected"
    block += f"ensure({valid});return elapsed;\n" + "}}\n"
    call = q + ("." if java else "::") + "time(input,k,expected)"
    return block, call


def driver(top, groups, java):
    src = (top / ("NativeRuntime.java" if java else "native_runtime.hpp")).read_text()
    if java:
        src += "\nclass Timing extends NativeRuntime {\n"
    else:
        src = "#include <chrono>\n#include <fstream>\n" + src + "\n"
    runs = ["switch(n){"]
    for n, group in groups.items():
        calls = []
        for i, entry in enumerate(group):
            path = top / str(n) / entry["file"]
            assert path.parent == top / str(n) and not path.is_symlink()
            assert sha256(path.read_bytes()).hexdigest() == entry["source_sha256"]
            block, call = wrapper(n, i, path.read_text(), java)
            src += block
            calls.append(call)
        runs.append(f"case {n}: " + "{")
        runs.append(f"int versions={len(calls)};")
        runs.append(f"for(int round=0;round<{WARMUP+SAMPLES};round++)" + r"""{
          for(int j=0;j<versions;j++){
            int which=(j+round)%versions;
            ELAPSED elapsed=0;
            switch(which){
        """)
        for i, call in enumerate(calls):
            runs.append(f"case {i}:elapsed={call};break;")
        runs.append("default: ensure(false);}")
        runs.append(f"if(round>={WARMUP})" + "{ensure(elapsed>0);WRITE;} }} break;}")
    runs.append("default:ensure(false);}")
    code = "\n".join(runs)
    if java:
        src += r"""
        public static void main(String[] args) throws Exception {
            try(DataInputStream stream=new DataInputStream(new BufferedInputStream(new FileInputStream("cases.dat")))){
                int count=stream.readInt();
                for(int caseId=0;caseId<count;++caseId){
                    int n=stream.readInt(),k=stream.readInt();
                    int[] input=new int[stream.readInt()],expected=new int[stream.readInt()];
                    for(int i=0;i<input.length;i++)input[i]=stream.readInt();
                    for(int i=0;i<expected.length;i++)expected[i]=stream.readInt();
        """
        src += code.replace("ELAPSED", "long").replace(
            "WRITE", 'System.out.println(caseId+" "+which+" "+elapsed)'
        )
        src += "\n}ensure(stream.read()==-1);}}}\n"
    else:
        src += r"""
        int main(){
            ifstream stream("cases.dat",ios::binary);
            auto integer=[&](){
                unsigned char bytes[4];
                ensure(bool(stream.read((char*)bytes,4)));
                unsigned value=0;
                for(auto x:bytes)value=(value<<8)|x;
                return value<=2147483647u ? int(value) : int((long long)value-4294967296LL);
            };
            int count=integer();
            for(int caseId=0;caseId<count;++caseId){
                int n=integer(),k=integer();
                int len=integer(),size=integer();
                vector<int> input(len),expected(size);
                for(auto& x:input)x=integer();
                for(auto& x:expected)x=integer();
        """
        src += code.replace("ELAPSED", "long long").replace(
            "WRITE", r"""cout<<caseId<<" "<<which<<" "<<elapsed<<"\n" """
        )
        src += "\n}ensure(stream.peek()==EOF);}\n"
    return src


def run(top, only=None, languages=("cpp", "java")):
    only = set(only or METHOD)
    assert __debug__ and only <= set(METHOD)
    idx = json.loads((top / "index.json").read_text(encoding="utf-8"))
    cases = list(inputs(only))
    assert {n for n, _, _ in cases} == only
    binary = struct.pack(">i", len(cases)) + b"".join(data for n, title, data in cases)
    rows = [
        dict(
            number=n, case=title, fixture_sha256=sha256(data).hexdigest(), languages={}
        )
        for n, title, data in cases
    ]
    environment = {}
    with tempfile.TemporaryDirectory(prefix="hot100_timing_") as tmp:
        tmp = Path(tmp)
        (tmp / "cases.dat").write_bytes(binary)
        for lang in languages:
            java = lang == "java"
            groups = {
                p["number"]: [e for e in p["entries"] if e["language"] == lang]
                for p in idx["questions"]
                if p["number"] in only
            }
            assert set(groups) == only and all(
                1 <= len(v) <= 3 for v in groups.values()
            )
            file = "Timing.java" if java else "timing.cpp"
            (tmp / file).write_text(driver(top, groups, java), encoding="utf-8")
            if java:
                build = ["javac", "-encoding", "UTF-8", "-g:none", file]
                execute = [
                    "java",
                    "-Xbatch",
                    "-Xms192m",
                    "-Xmx768m",
                    "-cp",
                    ".",
                    "Timing",
                ]
                version = ["java", "-version"]
            else:
                build = [
                    os.environ.get("CXX", "c++"),
                    "-O2",
                    "-std=c++17",
                    file,
                    "-o",
                    "timing",
                ]
                execute = ["./timing"]
                version = [build[0], "--version"]
            environment[lang] = subprocess.check_output(
                version, text=True, stderr=subprocess.STDOUT, timeout=20
            ).splitlines()[0]
            subprocess.run(build, cwd=tmp, check=True, timeout=420)
            reply = subprocess.check_output(execute, cwd=tmp, text=True, timeout=360)
            times = defaultdict(list)
            for line in reply.splitlines():
                i, v, ns = map(int, line.split())
                assert (
                    0 <= i < len(rows)
                    and 0 <= v < len(groups[rows[i]["number"]])
                    and ns > 0
                )
                times[(i, v)].append(ns)
            for i, row in enumerate(rows):
                results = []
                for v, e in enumerate(groups[row["number"]]):
                    raw = times[i, v]
                    assert len(raw) == SAMPLES
                    ordered = sorted(raw)
                    results.append(
                        dict(
                            source=e["file"],
                            sha256=e["source_sha256"],
                            median_us=statistics.median(raw) / 1000,
                            q1_us=ordered[5] / 1000,
                            q3_us=ordered[15] / 1000,
                            times_ns=raw,
                        )
                    )
                row["languages"][lang] = results
    return dict(
        mode="local_only",
        when=datetime.now(timezone.utc).isoformat(),
        environment=environment,
        system=platform.system(),
        arch=platform.machine(),
        warmups=WARMUP,
        repetitions=SAMPLES,
        cases=rows,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--only", type=int, nargs="+", choices=sorted(METHOD))
    p.add_argument(
        "--lang", nargs="+", choices=["cpp", "java"], default=["cpp", "java"]
    )
    a = p.parse_args()
    print(json.dumps(run(BASE, a.only, a.lang), ensure_ascii=False))
