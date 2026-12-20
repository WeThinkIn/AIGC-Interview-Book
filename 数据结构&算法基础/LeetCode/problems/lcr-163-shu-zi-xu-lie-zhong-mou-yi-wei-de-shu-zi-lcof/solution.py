class Solution:
    def findKthNumber(self, k):
        if k == 0:
            return 0
        width, base = 1, 1
        k -= 1
        while k >= 9 * width * base:
            k -= 9 * width * base
            base *= 10
            width += 1
        offset, digit = divmod(k, width)
        return (base + offset) // (10 ** (width - 1 - digit)) % 10
