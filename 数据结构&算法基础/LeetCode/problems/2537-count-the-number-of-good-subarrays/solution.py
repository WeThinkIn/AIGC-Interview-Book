class Solution:
    def countGood(self, nums, k):
        counts = {}
        pairs = left = ans = 0
        for x in nums:
            c = counts.get(x, 0)
            pairs += c
            counts[x] = c + 1
            while pairs >= k:
                y = nums[left]
                left += 1
                counts[y] -= 1
                pairs -= counts[y]
            ans += left
        return ans
