class Solution:
    def maxTurbulenceSize(self, arr):
        length = best = 1
        last = 0
        for i in range(1, len(arr)):
            cur = (arr[i] > arr[i - 1]) - (arr[i] < arr[i - 1])
            if not cur:
                length = 1
            elif cur == -last:
                length += 1
            else:
                length = 2
            if length > best:
                best = length
            last = cur
        return best
