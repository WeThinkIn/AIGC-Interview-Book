class Solution:
    def numsSameConsecDiff(self, n, k):
        out = list(range(1, 10))
        for _ in range(n - 1):
            nxt = []
            for x in out:
                last = x % 10
                if last >= k:
                    nxt.append(10 * x + last - k)
                if k and last + k <= 9:
                    nxt.append(10 * x + last + k)
            out = nxt
        return out
