from collections import deque


class Solution:
    def minInteger(self, num, k):
        n = len(num)
        at = [deque() for _ in range(10)]
        for i, x in enumerate(num, 1):
            at[int(x)].append(i)
        bit = [0] * (n + 1)
        alive = bytearray([1]) * (n + 1)
        out = []
        for _ in range(n):
            if not k:
                break
            for q in at:
                if not q:
                    continue
                p = q[0]
                cost = p - 1
                j = p - 1
                while j:
                    cost -= bit[j]
                    j -= j & -j
                if cost <= k:
                    out.append(num[p - 1])
                    alive[p] = 0
                    k -= cost
                    q.popleft()
                    while p <= n:
                        bit[p] += 1
                        p += p & -p
                    break
        return "".join(out) + "".join(x for i, x in enumerate(num, 1) if alive[i])
