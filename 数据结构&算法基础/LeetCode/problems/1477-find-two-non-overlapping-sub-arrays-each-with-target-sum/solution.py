class Solution:
    def minSumOfLengths(self, arr, target):
        n = len(arr)
        shortest = [n + 1] * (n + 1)
        left = total = 0
        ans = n + 1
        for right, x in enumerate(arr):
            total += x
            while total > target:
                total -= arr[left]
                left += 1
            shortest[right + 1] = shortest[right]
            if total == target:
                length = right - left + 1
                ans = min(ans, length + shortest[left])
                shortest[right + 1] = min(shortest[right], length)
        return ans if ans <= n else -1
