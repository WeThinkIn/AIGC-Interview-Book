class Solution:
    def superPow(self, a, b):
        a %= 1337
        value = 1
        for digit in b:
            value = pow(value, 10, 1337) * pow(a, digit, 1337) % 1337
        return value
