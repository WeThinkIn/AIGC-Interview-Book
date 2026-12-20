from bisect import bisect_right


class Solution:
    def kIncreasing(self, arr, k):
        n = len(arr)
        keep = 0
        for start in range(k):
            tails = []
            for i in range(start, n, k):
                x = arr[i]
                j = bisect_right(tails, x)
                if j == len(tails):
                    tails.append(x)
                else:
                    tails[j] = x
            keep += len(tails)
        return n - keep
