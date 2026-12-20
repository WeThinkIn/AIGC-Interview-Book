class Solution:
    def longestWPI(self, hours):
        score = best = 0
        first = {}
        for i, h in enumerate(hours):
            score += 1 if h > 8 else -1
            if score > 0:
                best = i + 1
            elif score - 1 in first:
                best = max(best, i - first[score - 1])
            first.setdefault(score, i)
        return best
