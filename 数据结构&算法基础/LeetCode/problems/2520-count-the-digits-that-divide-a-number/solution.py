class Solution:
    def countDigits(self, num):
        return sum(num % int(c) == 0 for c in str(num))
