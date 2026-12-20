class Solution:
    def integerReplacement(self, n):
        steps = 0
        while n > 1:
            if n & 1:
                n += 1 if n > 3 and n & 2 else -1
                steps += 1
            shifts = (n & -n).bit_length() - 1
            n >>= shifts
            steps += shifts
        return steps
