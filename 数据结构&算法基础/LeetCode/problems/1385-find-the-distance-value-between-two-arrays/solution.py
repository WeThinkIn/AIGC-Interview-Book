from bisect import bisect_left


class Solution:
    def findTheDistanceValue(self, arr1, arr2, d):
        a = sorted(arr2)
        ans = 0
        for x in arr1:
            i = bisect_left(a, x - d)
            ans += i == len(a) or a[i] > x + d
        return ans
