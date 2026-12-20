from bisect import bisect_left, bisect_right


class Solution:
    def findSpecialInteger(self, arr):
        n = len(arr)
        for i in (n // 4, n // 2, 3 * n // 4):
            v = arr[i]
            if bisect_right(arr, v) - bisect_left(arr, v) > n // 4:
                return v
