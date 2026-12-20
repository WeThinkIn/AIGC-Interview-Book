class Solution:
    def leastMinutes(self, n):
        return (n - 1).bit_length() + 1
