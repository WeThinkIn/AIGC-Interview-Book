class Solution:
    def convertToBase7(self, num):
        if not num:
            return "0"
        x = abs(num)
        out = []
        while x:
            x, digit = divmod(x, 7)
            out.append(str(digit))
        if num < 0:
            out.append("-")
        return "".join(reversed(out))
