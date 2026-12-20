class Solution:
    def countOrders(self, n):
        ans = 1
        for i in range(2, n + 1):
            ans = ans * i * (2 * i - 1) % 1000000007
        return ans
