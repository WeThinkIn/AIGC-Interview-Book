class Solution:
    def waysToBuyPensPencils(self, total, cost1, cost2):
        a, m = cost1, cost2
        n, b = divmod(total, a)
        n += 1
        ans = n
        while True:
            q, a = divmod(a, m)
            ans += q * n * (n - 1) // 2
            q, b = divmod(b, m)
            ans += q * n
            end = a * n + b
            if end < m:
                return ans
            n, b = divmod(end, m)
            a, m = m, a
