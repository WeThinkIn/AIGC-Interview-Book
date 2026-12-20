class Solution:
    def stoneGameIX(self, stones):
        a = b = c = 0
        for x in stones:
            r = x % 3
            if r == 0:
                a += 1
            elif r == 1:
                b += 1
            else:
                c += 1
        return abs(b - c) > 2 if a & 1 else b > 0 and c > 0
