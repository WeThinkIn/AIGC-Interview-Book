class Solution:
    def minimumAbsDifference(self, arr):
        arr.sort()
        pairs = []
        best = float("inf")
        for i in range(1, len(arr)):
            d = arr[i] - arr[i - 1]
            if d < best:
                best = d
                pairs = []
            if d == best:
                pairs.append([arr[i - 1], arr[i]])
        return pairs
