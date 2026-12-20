class Solution:
    def movesToStamp(self, stamp, target):
        m, n = len(stamp), len(target)
        waiting = [[] for _ in target]
        missing = [0] * (n - m + 1)
        ready = []
        for i in range(n - m + 1):
            for j, c in enumerate(stamp, i):
                if target[j] != c:
                    waiting[j].append(i)
                    missing[i] += 1
            if missing[i] == 0:
                ready.append(i)
        erased = bytearray(n)
        moves = []
        while ready:
            start = ready.pop()
            changed = False
            for j in range(start, start + m):
                if erased[j]:
                    continue
                erased[j] = 1
                changed = True
                for i in waiting[j]:
                    missing[i] -= 1
                    if missing[i] == 0:
                        ready.append(i)
            if changed:
                moves.append(start)
        return moves[::-1] if all(erased) else []
