class Solution:
    def getLucky(self, s, k):
        ans = 0
        for c in s:
            a, b = divmod(ord(c) - 96, 10)
            ans += a + b
        for _ in range(k - 1):
            if ans < 10:
                break
            ans = sum(map(int, str(ans)))
        return ans
