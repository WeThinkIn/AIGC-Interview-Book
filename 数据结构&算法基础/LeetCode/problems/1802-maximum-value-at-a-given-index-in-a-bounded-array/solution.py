class Solution:
    def maxValue(self, n, index, maxSum):
        def side(top, length):
            k = min(top - 1, length)
            return k * (2 * top - k - 1) // 2 + length - k

        l, r = 1, maxSum - n + 1
        while l < r:
            x = (l + r + 1) // 2
            if x + side(x, index) + side(x, n - 1 - index) <= maxSum:
                l = x
            else:
                r = x - 1
        return l
