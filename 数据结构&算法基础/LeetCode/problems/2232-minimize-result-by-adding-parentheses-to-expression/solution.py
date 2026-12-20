class Solution:
    def minimizeResult(self, expression):
        a, b = expression.split("+")
        best = float("inf")
        for i in range(len(a)):
            left = int(a[:i] or 1)
            x = int(a[i:])
            for j in range(1, len(b) + 1):
                value = left * (x + int(b[:j])) * int(b[j:] or 1)
                if value < best:
                    best = value
                    ans = a[:i] + "(" + a[i:] + "+" + b[:j] + ")" + b[j:]
        return ans
