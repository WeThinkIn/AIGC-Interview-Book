class Solution:
    def shuffle(self, nums, n):
        out = [0] * (2 * n)
        out[::2] = nums[:n]
        out[1::2] = nums[n:]
        return out
