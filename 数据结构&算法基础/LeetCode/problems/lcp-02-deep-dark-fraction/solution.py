class Solution:
    def fraction(self, cont):
        p, q = 1, 0
        for a in reversed(cont):
            p, q = a * p + q, p
        return [p, q]
