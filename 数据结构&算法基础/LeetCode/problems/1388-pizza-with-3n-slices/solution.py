class Solution:
    def maxSizeSlices(self, slices):
        count = len(slices) // 3

        def line(a):
            prev = [0] + [-float("inf")] * count
            older = prev
            for i, x in enumerate(a, 1):
                cur = prev.copy()
                for j in range(1, min(count, (i + 1) // 2) + 1):
                    cur[j] = max(prev[j], older[j - 1] + x)
                older, prev = prev, cur
            return prev[count]

        return max(line(slices[1:]), line(slices[:-1]))
