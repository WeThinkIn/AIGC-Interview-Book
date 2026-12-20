from collections import Counter


class Solution:
    def largestValsFromLabels(self, values, labels, numWanted, useLimit):
        used = Counter()
        ans = 0
        for v, c in sorted(zip(values, labels), reverse=True):
            if used[c] >= useLimit:
                continue
            used[c] += 1
            ans += v
            numWanted -= 1
            if not numWanted:
                break
        return ans
