class Solution:
    def encryptionCalculate(self, dataA, dataB):
        mask = 0xFFFFFFFF
        a, b = dataA & mask, dataB & mask
        while b:
            a, b = (a ^ b) & mask, ((a & b) << 1) & mask
        return a if a <= 0x7FFFFFFF else ~(a ^ mask)
