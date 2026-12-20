class Solution:
    def rearrangeArray(self, nums):
        ans = [0] * len(nums)
        p, q = 0, 1
        for x in nums:
            if x > 0:
                ans[p] = x
                p += 2
            else:
                ans[q] = x
                q += 2
        return ans
