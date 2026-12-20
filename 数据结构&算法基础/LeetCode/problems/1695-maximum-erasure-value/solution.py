class Solution:
    def maximumUniqueSubarray(self, nums):
        seen = set()
        left = total = best = 0
        for x in nums:
            while x in seen:
                y = nums[left]
                left += 1
                total -= y
                seen.remove(y)
            seen.add(x)
            total += x
            best = max(best, total)
        return best
