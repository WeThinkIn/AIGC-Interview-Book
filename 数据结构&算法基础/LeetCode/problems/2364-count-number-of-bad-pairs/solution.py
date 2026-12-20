class Solution:
    def countBadPairs(self, nums):
        seen = {}
        bad = 0
        for i, x in enumerate(nums):
            key = x - i
            count = seen.get(key, 0)
            bad += i - count
            seen[key] = count + 1
        return bad
