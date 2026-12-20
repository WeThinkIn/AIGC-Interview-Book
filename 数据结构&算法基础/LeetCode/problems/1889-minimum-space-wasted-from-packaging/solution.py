from bisect import bisect_right


class Solution:
    def minWastedSpace(self, packages, boxes):
        a = sorted(packages)
        best = float("inf")
        for sizes in boxes:
            if max(sizes) < a[-1]:
                continue
            total = i = 0
            for x in sorted(sizes):
                j = bisect_right(a, x, i)
                total += x * (j - i)
                i = j
                if i == len(a) or total >= best:
                    break
            if i == len(a):
                best = min(best, total)
        return -1 if best == float("inf") else (best - sum(a)) % 1000000007
