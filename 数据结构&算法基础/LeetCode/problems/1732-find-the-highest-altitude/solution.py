from itertools import accumulate


class Solution:
    def largestAltitude(self, gain):
        return max(accumulate(gain, initial=0))
