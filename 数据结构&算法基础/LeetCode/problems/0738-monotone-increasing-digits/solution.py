class Solution:
    def monotoneIncreasingDigits(self, n):
        digits = list(str(n))
        start = len(digits)
        for i in range(len(digits) - 1, 0, -1):
            if digits[i] < digits[i - 1]:
                digits[i - 1] = str(int(digits[i - 1]) - 1)
                start = i
        for i in range(start, len(digits)):
            digits[i] = "9"
        return int("".join(digits))
