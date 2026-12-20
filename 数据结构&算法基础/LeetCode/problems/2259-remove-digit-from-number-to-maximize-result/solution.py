class Solution:
    def removeDigit(self, number, digit):
        idx = -1
        for i, x in enumerate(number):
            if x == digit:
                idx = i
                if i + 1 < len(number) and number[i + 1] > digit:
                    break
        return number[:idx] + number[idx + 1 :]
