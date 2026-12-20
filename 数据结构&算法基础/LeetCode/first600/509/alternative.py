class Solution:
    def fib(self, n):
        a, b = 0, 1
        for i in range(n.bit_length() - 1, -1, -1):
            p = a * (2 * b - a)
            q = a * a + b * b
            a, b = (q, p + q) if n >> i & 1 else (p, q)
        return a
