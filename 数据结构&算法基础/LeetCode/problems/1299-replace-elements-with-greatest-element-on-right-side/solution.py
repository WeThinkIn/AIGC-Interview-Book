class Solution:
    def replaceElements(self, arr):
        best = -1
        for i in range(len(arr) - 1, -1, -1):
            x = arr[i]
            arr[i] = best
            if x > best:
                best = x
        return arr
