class Solution:
    def kConcatenationMaxSum(self, arr, k):
        best = ending = 0
        for _ in range(min(k, 2)):
            for x in arr:
                ending = max(0, ending + x)
                best = max(best, ending)
        if k > 2:
            best += max(0, sum(arr)) * (k - 2)
        return best % 1000000007
