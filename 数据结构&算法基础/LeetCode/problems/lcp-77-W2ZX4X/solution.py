class Solution:
    def runeReserve(self, runes):
        runes.sort()
        start = best = 0
        for i, x in enumerate(runes):
            if i and x - runes[i - 1] > 1:
                start = i
            best = max(best, i - start + 1)
        return best
