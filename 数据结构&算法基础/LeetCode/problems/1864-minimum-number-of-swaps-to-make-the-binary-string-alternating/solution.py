class Solution:
    def minSwaps(self, s):
        ones = s.count("1")
        zeros = len(s) - ones
        if abs(ones - zeros) > 1:
            return -1
        first = s[::2].count("1")
        if ones > zeros:
            return ones - first
        if ones < zeros:
            return first
        return min(first, ones - first)
