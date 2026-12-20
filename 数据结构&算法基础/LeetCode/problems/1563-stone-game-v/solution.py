from itertools import accumulate


class Solution:
    def stoneGameV(self, stoneValue):
        n = len(stoneValue)
        p = list(accumulate(stoneValue, initial=0))
        left = [[0] * n for _ in range(n)]
        right = [[0] * n for _ in range(n)]
        ans = 0
        for i in range(n - 1, -1, -1):
            left[i][i] = right[i][i] = stoneValue[i]
            mid = i
            for j in range(i + 1, n):
                total = p[j + 1] - p[i]
                while mid < j and 2 * (p[mid + 1] - p[i]) <= total:
                    mid += 1
                ans = left[i][mid - 1] if mid > i else 0
                start = mid if 2 * (p[mid] - p[i]) == total else mid + 1
                if start <= j:
                    ans = max(ans, right[start][j])
                left[i][j] = max(left[i][j - 1], ans + total)
                right[i][j] = max(right[i + 1][j], ans + total)
        return ans
