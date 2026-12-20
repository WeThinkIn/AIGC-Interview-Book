class Solution:
    def makeIntegerBeautiful(self, n, target):
        x = n
        unit = 1
        while sum(map(int, str(x))) > target:
            unit *= 10
            x = (x + unit - 1) // unit * unit
        return x - n
