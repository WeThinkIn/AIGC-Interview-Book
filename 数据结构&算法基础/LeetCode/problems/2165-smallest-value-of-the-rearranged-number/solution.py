class Solution:
    def smallestNumber(self, num):
        if not num:
            return 0
        digits = sorted(str(abs(num)), reverse=num < 0)
        if num < 0:
            return -int("".join(digits))
        i = 0
        while digits[i] == "0":
            i += 1
        digits[0], digits[i] = digits[i], digits[0]
        return int("".join(digits))
