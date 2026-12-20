class Solution:
    def concatenatedBinary(self, n):
        mod = 1000000007
        value = 0
        for i in range(1, n + 1):
            value = ((value << i.bit_length()) + i) % mod
        return value
