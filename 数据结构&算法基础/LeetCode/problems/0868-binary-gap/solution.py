class Solution:
    def binaryGap(self, n):
        best = 0
        last = None
        i = 0
        while n:
            if n & 1:
                if last is not None:
                    best = max(best, i - last)
                last = i
            i += 1
            n >>= 1
        return best
