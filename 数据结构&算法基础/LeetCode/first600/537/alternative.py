class Solution:
    def complexNumberMultiply(self, num1, num2):
        a, _, b = num1.partition("+")
        c, _, d = num2.partition("+")
        a, b, c, d = int(a), int(b[:-1]), int(c), int(d[:-1])
        return f"{a * c - b * d}+{a * d + b * c}i"
