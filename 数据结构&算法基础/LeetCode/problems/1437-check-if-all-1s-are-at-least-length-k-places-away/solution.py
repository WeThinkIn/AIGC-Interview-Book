class Solution:
    def kLengthApart(self, nums, k):
        last = -k - 1
        for i, x in enumerate(nums):
            if x:
                if i - last <= k:
                    return False
                last = i
        return True
