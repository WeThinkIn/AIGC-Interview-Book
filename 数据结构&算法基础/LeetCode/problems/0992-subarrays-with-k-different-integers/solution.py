class Solution:
    def subarraysWithKDistinct(self, nums, k):
        def most(limit):
            freq = [0] * (len(nums) + 1)
            left = total = 0
            for right, v in enumerate(nums):
                if not freq[v]:
                    limit -= 1
                freq[v] += 1
                while limit < 0:
                    x = nums[left]
                    freq[x] -= 1
                    if not freq[x]:
                        limit += 1
                    left += 1
                total += right - left + 1
            return total

        return most(k) - most(k - 1)
