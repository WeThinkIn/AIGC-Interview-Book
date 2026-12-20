class Solution:
    def findTheString(self, lcp):
        n = len(lcp)
        a = [0] * n
        label = 0
        for i, row in enumerate(lcp):
            if a[i]:
                continue
            label += 1
            if label > 26:
                return ""
            for j in range(i, n):
                if row[j]:
                    a[j] = label
            if not a[i]:
                return ""
        for i, row in enumerate(lcp):
            nxt = lcp[i + 1] if i + 1 < n else None
            for j, v in enumerate(row):
                if a[i] != a[j]:
                    if v:
                        return ""
                elif v != 1 + (nxt[j + 1] if nxt is not None and j + 1 < n else 0):
                    return ""
        return "".join(chr(96 + x) for x in a)
