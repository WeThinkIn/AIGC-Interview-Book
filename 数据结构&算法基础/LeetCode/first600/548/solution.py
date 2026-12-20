from itertools import accumulate


class Solution:
    def splitArray(self, nums):
        n = len(nums)
        prefix = list(accumulate(nums, initial=0))
        for mid in range(3, n - 3):
            left = {
                prefix[i]
                for i in range(1, mid - 1)
                if prefix[i] == prefix[mid] - prefix[i + 1]
            }
            if not left:
                continue
            for k in range(mid + 2, n - 1):
                v = prefix[k] - prefix[mid + 1]
                if v in left and v == prefix[n] - prefix[k + 1]:
                    return True
        return False
