class Solution:
    def rearrangeArray(self, nums):
        out = nums[:]
        for i in range(1, len(out), 2):
            if out[i] < out[i - 1]:
                out[i], out[i - 1] = out[i - 1], out[i]
            if i + 1 < len(out) and out[i] < out[i + 1]:
                out[i], out[i + 1] = out[i + 1], out[i]
        return out
