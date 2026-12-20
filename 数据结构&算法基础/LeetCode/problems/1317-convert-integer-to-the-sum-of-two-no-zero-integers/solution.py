class Solution:
    def getNoZeroIntegers(self, n):
        a = 0
        place = 1
        rest = n
        while rest > 1:
            digit = 2 if rest % 10 == 1 else 1
            a += digit * place
            rest = (rest - digit) // 10
            place *= 10
        return [a, n - a]
