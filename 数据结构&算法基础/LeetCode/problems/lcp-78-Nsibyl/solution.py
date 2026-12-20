class Solution:
    def rampartDefensiveLine(self, rampart):
        gaps = [rampart[i][0] - rampart[i - 1][1] for i in range(1, len(rampart))]
        lo, hi = 0, sum(gaps) // (len(rampart) - 2)
        while lo < hi:
            t = (lo + hi + 1) // 2
            free = gaps[0]
            for i in range(1, len(gaps)):
                free = gaps[i] - max(0, t - free)
                if free < 0:
                    break
            if free < 0:
                hi = t - 1
            else:
                lo = t
        return lo
