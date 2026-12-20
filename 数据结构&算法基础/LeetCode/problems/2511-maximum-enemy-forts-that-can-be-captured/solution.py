class Solution:
    def captureForts(self, forts):
        last = -1
        best = 0
        for i, x in enumerate(forts):
            if x:
                if last >= 0 and forts[last] != x:
                    best = max(best, i - last - 1)
                last = i
        return best
