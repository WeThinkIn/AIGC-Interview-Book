class Solution:
    def stoneGameIII(self, stoneValue):
        n = len(stoneValue)
        a = b = c = 0
        for i in range(n - 1, -1, -1):
            total = stoneValue[i]
            best = total - a
            if i + 1 < n:
                total += stoneValue[i + 1]
                best = max(best, total - b)
            if i + 2 < n:
                total += stoneValue[i + 2]
                best = max(best, total - c)
            a, b, c = best, a, b
        return "Alice" if a > 0 else "Bob" if a < 0 else "Tie"
