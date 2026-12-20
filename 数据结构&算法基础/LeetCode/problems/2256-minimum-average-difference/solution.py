class Solution:
    def minimumAverageDifference(self, nums):
        total = sum(nums)
        n = len(nums)
        s = 0
        best = float("inf")
        for i, x in enumerate(nums, 1):
            s += x
            right = (total - s) // (n - i) if i < n else 0
            d = abs(s // i - right)
            if d < best:
                best = d
                index = i - 1
                if not d:
                    break
        return index
