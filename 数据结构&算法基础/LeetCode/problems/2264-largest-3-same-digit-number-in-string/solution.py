class Solution:
    def largestGoodInteger(self, num):
        for digit in "9876543210":
            key = digit * 3
            if key in num:
                return key
        return ""
