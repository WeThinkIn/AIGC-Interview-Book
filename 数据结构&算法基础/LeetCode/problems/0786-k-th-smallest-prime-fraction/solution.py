class Solution:
    def kthSmallestPrimeFraction(self, arr, k):
        n = len(arr)
        scale = arr[-1] ** 2 + 1
        lo, hi = 0, scale
        while lo < hi:
            mid = (lo + hi) // 2
            count = i = 0
            for b in arr:
                while i < n and arr[i] * scale <= mid * b:
                    i += 1
                count += i
            if count < k:
                lo = mid + 1
            else:
                hi = mid
        i = x = 0
        y = 1
        for b in arr:
            while i < n and arr[i] * scale <= lo * b:
                i += 1
            if i and arr[i - 1] * y > x * b:
                x, y = arr[i - 1], b
        return [x, y]
