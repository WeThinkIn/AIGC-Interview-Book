class Solution:
    def intervalIntersection(self, firstList, secondList):
        i = j = 0
        out = []
        while i < len(firstList) and j < len(secondList):
            a, b = firstList[i]
            c, d = secondList[j]
            lo = max(a, c)
            hi = min(b, d)
            if lo <= hi:
                out.append([lo, hi])
            if b <= d:
                i += 1
            if d <= b:
                j += 1
        return out
