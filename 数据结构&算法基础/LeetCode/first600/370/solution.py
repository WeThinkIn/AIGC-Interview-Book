from itertools import accumulate


class Solution:
    def getModifiedArray(self, length, updates):
        diff = [0] * length
        for l, r, v in updates:
            diff[l] += v
            if r + 1 < length:
                diff[r + 1] -= v
        return list(accumulate(diff))
