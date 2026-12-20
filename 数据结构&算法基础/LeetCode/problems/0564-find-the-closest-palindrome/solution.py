class Solution:
    def nearestPalindromic(self, n):
        length = len(n)
        half = (length + 1) // 2
        prefix = int(n[:half])
        value = int(n)
        choices = {10 ** (length - 1) - 1, 10**length + 1}
        for x in (prefix - 1, prefix, prefix + 1):
            left = str(x)
            if len(left) == half:
                choices.add(int(left + left[: length // 2][::-1]))
        choices.discard(value)
        return str(min(choices, key=lambda x: (abs(x - value), x)))
