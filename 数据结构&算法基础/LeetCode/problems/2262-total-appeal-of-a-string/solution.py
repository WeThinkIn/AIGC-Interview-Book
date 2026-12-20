class Solution:
    def appealSum(self, s):
        last = {}
        total = 0
        n = len(s)
        for i, c in enumerate(s):
            total += (i - last.get(c, -1)) * (n - i)
            last[c] = i
        return total
