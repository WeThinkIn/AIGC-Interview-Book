class Solution:
    def strWithout3a3b(self, a, b):
        out = []
        while a + b:
            if len(out) >= 2 and out[-1] == out[-2]:
                pick_a = out[-1] == "b"
            else:
                pick_a = a >= b
            if pick_a:
                out.append("a")
                a -= 1
            else:
                out.append("b")
                b -= 1
        return "".join(out)
