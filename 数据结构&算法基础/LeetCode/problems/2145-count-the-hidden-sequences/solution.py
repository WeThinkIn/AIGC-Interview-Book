class Solution:
    def numberOfArrays(self, differences, lower, upper):
        cur = low = high = 0
        for d in differences:
            cur += d
            if cur < low:
                low = cur
            if cur > high:
                high = cur
        return max(0, upper - lower + 1 - high + low)
