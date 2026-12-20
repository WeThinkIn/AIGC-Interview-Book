"""Run SQL in a new, private, socket-only PostgreSQL cluster. Does not connect to existing databases."""

import argparse, json, os, re, shutil, subprocess, runpy, tempfile
from pathlib import Path
from contextlib import contextmanager
from decimal import Decimal
from hashlib import sha256

BASE = Path(__file__).resolve().parent


def digest(p):
    return sha256(p.read_bytes()).hexdigest()


@contextmanager
def pg():
    bin_dir = os.environ.get("PG_600_BIN")
    if not bin_dir:
        vendor = BASE.parents[1] / "vendor/range_600_pg/pgserver/pginstall/bin"
        bin_dir = (
            vendor
            if (vendor / "postgres").is_file()
            else Path(shutil.which("initdb") or "initdb").parent
        )
    tools = Path(bin_dir).resolve()
    if not (tools / "initdb").is_file():
        raise RuntimeError(
            "Set PG_600_BIN to a directory containing PostgreSQL initdb, pg_ctl and psql."
        )
    env = {k: v for k, v in os.environ.items() if not k.startswith("PG")}
    env["LC_ALL"] = "C"
    with tempfile.TemporaryDirectory(
        prefix="lc6_", dir="/tmp" if Path("/tmp").is_dir() else None
    ) as d:
        path = Path(d)

        def command(app, *args, sql=None):
            p = subprocess.run(
                [str(tools / app), *args],
                cwd=d,
                env=env,
                text=True,
                capture_output=True,
                input=sql,
                timeout=120,
            )
            if p.returncode:
                raise RuntimeError(p.stderr[-1200:] + p.stdout[-500:])
            return p.stdout.strip()

        command(
            "initdb",
            "-D",
            "data",
            "-U",
            "lc_test",
            "-A",
            "trust",
            "--no-locale",
            "--encoding=UTF8",
            "--no-sync",
        )
        command(
            "pg_ctl",
            "-D",
            "data",
            "-w",
            "-l",
            "server.log",
            "-o",
            f"-k {path} -h '' -F -c unix_socket_permissions=0700",
            "start",
        )
        try:

            def execute(stmt):
                result = command(
                    "psql",
                    "-U",
                    "lc_test",
                    "-h",
                    d,
                    "-d",
                    "postgres",
                    "-X",
                    "-qAt",
                    "-v",
                    "ON_ERROR_STOP=1",
                    sql=stmt,
                )
                return [list(json.loads(line).values()) for line in result.splitlines()]

            yield execute
        finally:
            command("pg_ctl", "-D", "data", "-w", "-m", "immediate", "stop")


def ident(name):
    assert re.fullmatch("[a-zA-Z_][a-zA-Z_0-9]*", name)
    return name


def qliteral(value):
    if value is None:
        return "NULL"
    if type(value) in (int, float):
        return str(value)
    return "'" + str(value).replace("'", "''") + "'"


def table_type(c):
    if c in [
        "name",
        "firstName",
        "lastName",
        "city",
        "state",
        "email",
        "department",
        "status",
        "request_at",
        "banned",
        "role",
        "continent",
        "student",
        "action",
        "gender",
        "student_name",
        "dept_name",
        "company",
        "class",
    ]:
        return "text"
    if c in ("event_date", "recordDate", "accept_date", "request_date"):
        return "date"
    if c == "score":
        return "numeric"
    if c in ("lat", "lon", "tiv_2015", "tiv_2016"):
        return "double precision"
    return "bigint" if c == "gdp" else "integer"


def sql_case(n, entry, case, src):
    sql = ["BEGIN;"]
    for (name, cols), rows in zip(entry["tables"].items(), case["args"], strict=True):
        schema = ",".join(ident(c) + " " + table_type(c) for c in cols)
        sql.append(f"CREATE TEMP TABLE {ident(name)}({schema});")
        if rows:
            values = ",".join("(" + ",".join(map(qliteral, row)) + ")" for row in rows)
            sql.append(f"INSERT INTO {name} VALUES {values};")
    if n == 196:
        sql.append(src)
        src = "SELECT id,email FROM Person"
    elif n == 177:
        sql.append(src)
        src = f"SELECT * FROM NthHighestSalary({int(case['argument'])})"
    sql.append(
        "SELECT row_to_json(reply) FROM (" + src.strip().rstrip(";") + ") AS reply;"
    )
    sql.append("ROLLBACK;")
    return "\n".join(sql)


def pandas_case(entry, case, fn):
    import pandas as pd

    dfs = []
    for cols, rows in zip(entry["tables"].values(), case["args"], strict=True):
        df = pd.DataFrame(rows, columns=cols)
        for c in cols:
            if table_type(c) == "date":
                df[c] = pd.to_datetime(df[c])
            elif table_type(c) in ("integer", "bigint"):
                df[c] = pd.to_numeric(df[c])
        dfs.append(df)
    result = fn(*dfs, *([case["argument"]] if case["argument"] is not None else []))
    if entry["api"] == "delete_duplicate_emails":
        assert result is None
        result = dfs[0]
    assert isinstance(result, pd.DataFrame)

    def clean(v):
        if pd.isna(v):
            return None
        if isinstance(v, pd.Timestamp):
            return v.strftime("%Y-%m-%d")
        return v.item() if hasattr(v, "item") else v

    return [
        [clean(x) for x in row] for row in result.itertuples(index=False, name=None)
    ]


def verify(n, actual, want):
    def norm(row):
        return tuple(
            str(Decimal(str(v)).normalize()) if type(v) in (float, int) else v
            for v in row
        )

    left, right = [list(map(norm, rows)) for rows in (actual, want)]
    if n not in (178, 579, 580):
        left.sort(key=repr)
        right.sort(key=repr)
    if left != right:
        raise AssertionError((n, actual, want))


def shell(sources=None):
    cases = {
        192: [
            (
                "the day is sunny the the\nthe sunny is is\n",
                "the 4\nis 3\nsunny 2\nday 1\n",
            ),
            (" a  a    b \n", "a 2\nb 1\n"),
            ("a\n", "a 1\n"),
            ("a b " * 9 + "a\n", "a 10\nb 9\n"),
        ],
        193: [
            (
                "987-123-4567\n123 456 7890\n(123) 456-7890\n",
                "987-123-4567\n(123) 456-7890\n",
            ),
            ("0\n", ""),
            (
                "000-000-0000\n(100)  123-4567\n(100) 123-4567\n0(100) 123-4567\n",
                "000-000-0000\n(100) 123-4567\n",
            ),
        ],
        194: [
            ("name age\nalice 21\nryan 30\n", "name alice ryan\nage 21 30\n"),
            ("a\n", "a\n"),
            ("1 2 3\n", "1\n2\n3\n"),
            ("1\n2\n3\n", "1 2 3\n"),
        ],
        195: [
            ("".join("Line " + str(i) + "\n" for i in range(1, 11)), "Line 10\n"),
            ("a\n" * 9, ""),
            ("a\n" * 9 + "word with spaces\nb\n", "word with spaces\n"),
            ("a\n" * 9 + "\n", "\n"),
        ],
    }
    files = {}
    with tempfile.TemporaryDirectory() as d:
        for n, tests in cases.items():
            if sources is not None and n not in sources:
                continue
            file = sources[n] if sources is not None else BASE / str(n) / "solution.sh"
            for text, want in tests:
                (Path(d) / ("words.txt" if n == 192 else "file.txt")).write_text(text)
                got = subprocess.run(
                    ["bash", str(file)],
                    text=True,
                    capture_output=True,
                    check=True,
                    timeout=6,
                    cwd=d,
                ).stdout
                if got != want:
                    raise AssertionError((n, want, got))
            files[str(n)] = dict(bash=digest(file), public=1, extra=len(tests) - 1)
    return files


def run(mode="all"):
    examples = json.loads((BASE / "table_cases.json").read_text())
    results = {}
    if mode in ("all", "bash"):
        results.update(shell())
    if mode in ("all", "pandas"):
        for key, entry in examples.items():
            n = int(key)
            p = BASE / key / "pandas_answer.py"
            if not p.is_file():
                continue
            fn = runpy.run_path(str(p))[entry["api"]]
            for row in entry["cases"]:
                verify(n, pandas_case(entry, row, fn), row["want"])
            results.setdefault(key, {})["pythondata"] = digest(p)
    if mode in ("all", "sql"):
        with pg() as execute:
            for key, entry in examples.items():
                n = int(key)
                path = BASE / key / "solution.sql"
                source = path.read_text()
                for row in entry["cases"]:
                    verify(n, execute(sql_case(n, entry, row, source)), row["want"])
                results.setdefault(key, {})["postgresql"] = digest(path)
    for key in results:
        if key not in examples:
            continue
        tests = examples[key]["cases"]
        results[key].update(
            public=sum(c["public"] for c in tests),
            extra=sum(not c["public"] for c in tests),
        )
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--mode", choices=["all", "pandas", "sql", "bash"], default="all"
    )
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = run(args.mode)
    print(
        "Tests passed",
        args.mode,
        len(result),
        "questions",
        sum(len(set(x) - {"extra", "public"}) for x in result.values()),
        "implementations",
    )
    if args.output:
        args.output.write_text(json.dumps(result, indent=2) + "\n")
