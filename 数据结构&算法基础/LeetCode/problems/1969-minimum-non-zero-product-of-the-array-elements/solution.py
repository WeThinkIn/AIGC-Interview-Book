class Solution:
    def minNonZeroProduct(self, p):
        m = (1 << p) - 1
        return m * pow(m - 1, m // 2, 1000000007) % 1000000007
