class Solution:
    def maximizeWin(self, prizePositions, k):
        a = prizePositions
        left = start = best = ans = 0
        for right, x in enumerate(a):
            while x - a[left] > k:
                while a[left] - a[start] > k:
                    start += 1
                best = max(best, left - start + 1)
                left += 1
            ans = max(ans, best + right - left + 1)
        return ans
