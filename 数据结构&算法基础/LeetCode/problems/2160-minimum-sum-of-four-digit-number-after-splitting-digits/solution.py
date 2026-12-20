class Solution:
    def minimumSum(self, num):
        a, b, c, d = sorted(map(int, str(num)))
        return 10 * (a + b) + c + d
