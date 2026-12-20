class Solution:
    def numberOfSubarrays(self, nums, k):
        count = [0] * (len(nums) + 1)
        count[0] = 1
        odd = total = 0
        for x in nums:
            odd += x & 1
            if odd >= k:
                total += count[odd - k]
            count[odd] += 1
        return total
