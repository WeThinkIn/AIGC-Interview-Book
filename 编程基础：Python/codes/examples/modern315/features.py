"""Python 3.15: explicit lazy import, sentinel and immutable mappings."""

import copy
import pickle
import sys
lazy import fractions

MISSING = sentinel("MISSING")


def main() -> None:
    assert "fractions" not in sys.modules
    assert str(fractions.Fraction(1, 3)) == "1/3"
    assert "fractions" in sys.modules
    assert copy.deepcopy(MISSING) is MISSING
    assert pickle.loads(pickle.dumps(MISSING)) is MISSING
    config = frozendict(model="demo", batch=8)
    assert hash(config) == hash(frozendict(batch=8, model="demo"))
    nested = []
    shallow = frozendict(items=nested)
    nested.append(1)
    assert shallow["items"] == [1]
    try:
        hash(shallow)
    except TypeError:
        pass
    else:
        raise AssertionError("unhashable member accepted")
    print({"version": sys.version, "checks": "passed", "utf8_mode": sys.flags.utf8_mode})


if __name__ == "__main__":
    main()
