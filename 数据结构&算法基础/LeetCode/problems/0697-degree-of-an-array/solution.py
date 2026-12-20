class Solution:
    def findShortestSubArray(self, nums):
        starts = {}
        counts = {}
        degree = 0
        best = len(nums)
        for i, x in enumerate(nums):
            first = starts.setdefault(x, i)
            seen = counts.get(x, 0) + 1
            counts[x] = seen
            if seen > degree:
                degree, best = seen, i - first + 1
            elif seen == degree:
                best = min(best, i - first + 1)
        return best
