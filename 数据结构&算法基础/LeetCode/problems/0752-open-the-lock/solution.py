class Solution:
    def openLock(self, deadends, target):
        blocked = set(deadends)
        if "0000" in blocked or target in blocked:
            return -1
        if target == "0000":
            return 0
        a, b = {"0000"}, {target}
        used = blocked | a | b
        steps = 0
        while a and b:
            if len(a) > len(b):
                a, b = b, a
            nxt = set()
            steps += 1
            for s in a:
                for i, c in enumerate(s):
                    for delta in (-1, 1):
                        v = s[:i] + str((int(c) + delta) % 10) + s[i + 1 :]
                        if v in b:
                            return steps
                        if v not in used:
                            used.add(v)
                            nxt.add(v)
            a = nxt
        return -1
