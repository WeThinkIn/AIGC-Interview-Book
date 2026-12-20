class Solution:
    def integerReplacement(self, n):
        steps = 0
        while n != 1:
            if not n & 1:
                n >>= 1
            elif n == 3 or n & 3 == 1:
                n -= 1
            else:
                n += 1
            steps += 1
        return steps
