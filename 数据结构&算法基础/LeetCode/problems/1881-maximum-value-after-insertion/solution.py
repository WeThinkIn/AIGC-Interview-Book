class Solution:
    def maxValue(self, n, x):
        digit = str(x)
        negative = n[0] == "-"
        for i in range(int(negative), len(n)):
            if n[i] > digit if negative else n[i] < digit:
                return n[:i] + digit + n[i:]
        return n + digit
