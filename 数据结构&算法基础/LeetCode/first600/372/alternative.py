class Solution:
    def superPow(self, a, b):
        r = 0
        for x in b:
            r = (10 * r + x) % 570
        return pow(a, r or 570, 1337) if any(b) else 1
