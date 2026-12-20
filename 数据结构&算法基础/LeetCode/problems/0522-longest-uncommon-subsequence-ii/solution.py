from collections import Counter


class Solution:
    def findLUSlength(self, strs):
        counts = Counter(strs)
        ordered = sorted(counts, key=len, reverse=True)
        for i, s in enumerate(ordered):
            if counts[s] != 1:
                continue
            for j in range(i):
                t = ordered[j]
                if len(t) == len(s):
                    return len(s)
                remaining = iter(t)
                if all(c in remaining for c in s):
                    break
            else:
                return len(s)
        return -1
