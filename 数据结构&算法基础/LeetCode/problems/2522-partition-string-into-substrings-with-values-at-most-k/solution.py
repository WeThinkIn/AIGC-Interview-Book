class Solution:
    def minimumPartition(self, s, k):
        parts = value = 0
        for ch in s:
            d = ord(ch) - 48
            if d > k:
                return -1
            if value * 10 + d > k:
                parts += 1
                value = d
            else:
                value = value * 10 + d
        return parts + 1
