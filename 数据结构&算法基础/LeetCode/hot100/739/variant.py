class Solution:
    def dailyTemperatures(self, temperatures):
        n = len(temperatures)
        ans = [0] * n
        highest = -1
        for i in range(n - 1, -1, -1):
            x = temperatures[i]
            if x >= highest:
                highest = x
                continue
            j = i + 1
            while temperatures[j] <= x:
                j += ans[j]
            ans[i] = j - i
        return ans
