"""Call the same versioned C ABI used by the C and C++ examples."""
import ctypes as c
import sys


def check(condition):
    if not condition:
        raise RuntimeError("C ABI contract check failed")


def main(path):
    # Keep the library object alive until every handle and callback has gone.
    library = c.CDLL(path)
    create_type = c.CFUNCTYPE(c.c_int32, c.c_float, c.POINTER(c.c_void_p))
    destroy_type = c.CFUNCTYPE(None, c.c_void_p)
    run_type = c.CFUNCTYPE(
        c.c_int32, c.c_void_p, c.POINTER(c.c_float), c.c_size_t,
        c.POINTER(c.c_float), c.c_size_t,
    )
    message_type = c.CFUNCTYPE(c.c_char_p, c.c_int32)

    class Api(c.Structure):
        _fields_ = [
            ("version", c.c_uint32), ("size", c.c_uint32),
            ("create", create_type), ("destroy", destroy_type),
            ("run", run_type), ("message", message_type),
        ]

    library.ib_get_api.argtypes = [c.c_uint32]
    library.ib_get_api.restype = c.POINTER(Api)
    check(not library.ib_get_api(999))
    table = library.ib_get_api(1)
    check(bool(table))
    api = table.contents
    check(api.version == 1 and api.size >= c.sizeof(Api))
    session = c.c_void_p()
    check(api.create(2, c.byref(session)) == 0)
    try:
        data = (c.c_float * 3)(1, 2, -3)
        output = (c.c_float * 3)(9, 9, 9)
        check(api.run(session, data, 3, output, 2) == 2)
        check(list(output) == [9, 9, 9])
        check(api.run(session, data, 3, output, 3) == 0)
        check(list(output) == [2, 4, -6])
        check(api.message(0) == b"ok")
    finally:
        api.destroy(session)
    print("ctypes ABI, capacity error, values and destruction passed")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("usage: ctypes_demo.py /path/to/shared/library")
    main(sys.argv[1])
