def check(t,n,fn,args):
    if n == 384:
        from unittest.mock import patch

        obj = fn(*args[1][0])
        values = args[1][0][0]
        for call in args[0][1:]:
            out = getattr(obj, call)()
            if call == "reset":
                t.assertEqual(out, values)
            else:
                t.assertCountEqual(out, values)

                def reverse(a, size):
                    t.assertEqual(size, len(values))
                    t.assertEqual(list(a), values)
                    return list(reversed(a))

                with patch.dict(fn.shuffle.__globals__, {"sample": reverse}):
                    t.assertEqual(obj.shuffle(), values[::-1])
            out.append(None)
            t.assertEqual(obj.reset(), values)
        return
