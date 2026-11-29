"""Python 3.14+: t-strings, delayed annotations, buffered map, interpreters."""

import annotationlib
import asyncio
import html
import sys
import sysconfig
import threading
from concurrent.futures import InterpreterPoolExecutor, ThreadPoolExecutor
from string.templatelib import Interpolation, Template

from interview_python.processes import sum_squares


def html_text(template: Template) -> str:
    """Escape interpolations for HTML TEXT NODES only; literals must be trusted.

    Not an HTML/JS/CSS/URL/SQL general-purpose sanitizer. No format specs or
    conversions are accepted, so unsupported syntax fails explicitly.
    """
    parts = []
    for piece in template:
        if isinstance(piece, str):
            parts.append(piece)
        elif isinstance(piece, Interpolation):
            if piece.conversion is not None or piece.format_spec:
                raise ValueError("conversion/format specifications are unsupported")
            parts.append(html.escape(str(piece.value), quote=True))
    return "".join(parts)


def forward(value: Later) -> Later:
    return value


class Later:
    pass


def locked_count() -> int:
    counter = 0
    lock = threading.Lock()

    def increment() -> None:
        nonlocal counter
        for _ in range(2000):
            with lock:
                counter += 1

    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(lambda _: increment(), range(4), buffersize=4))
    return counter


async def queue_shutdown() -> None:
    queue = asyncio.Queue(maxsize=1)
    await queue.put(42)
    queue.shutdown()
    assert await queue.get() == 42
    queue.task_done()
    await queue.join()
    try:
        await queue.get()
    except asyncio.QueueShutDown:
        return
    raise AssertionError("drained closed queue must reject get")


def main() -> None:
    value = "<script>&"
    assert html_text(t"<p>{value}</p>") == "<p>&lt;script&gt;&amp;</p>"
    try:
        html_text(t"{value!r}")
    except ValueError:
        pass
    else:
        raise AssertionError("unsupported conversion was accepted")
    assert annotationlib.get_annotations(forward)["value"] is Later
    assert locked_count() == 8000
    with InterpreterPoolExecutor(max_workers=2) as pool:
        assert list(pool.map(sum_squares, [0, 10, 100], buffersize=2)) == [
            0,
            285,
            328350,
        ]
    asyncio.run(queue_shutdown())
    print(
        {
            "version": sys.version,
            "free_threaded_build": sysconfig.get_config_var("Py_GIL_DISABLED"),
            "gil_enabled": sys._is_gil_enabled(),
            "checks": "passed",
        }
    )


if __name__ == "__main__":
    main()
