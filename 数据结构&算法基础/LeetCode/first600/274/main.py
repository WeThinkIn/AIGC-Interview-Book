class Solution:
    def hIndex(self, citations):
        n = len(citations)
        counts = [0] * (n + 1)
        for c in citations:
            counts[min(c, n)] += 1
        papers = 0
        for h in range(n, 0, -1):
            papers += counts[h]
            if papers >= h:
                return h
        return 0
