class Solution:
    def addStrings(self, num1, num2):
        i, j = len(num1) - 1, len(num2) - 1
        carry = 0
        digits = []
        while i >= 0 or j >= 0 or carry:
            if i >= 0:
                carry += ord(num1[i]) - 48
                i -= 1
            if j >= 0:
                carry += ord(num2[j]) - 48
                j -= 1
            carry, d = divmod(carry, 10)
            digits.append(chr(48 + d))
        return "".join(reversed(digits))
