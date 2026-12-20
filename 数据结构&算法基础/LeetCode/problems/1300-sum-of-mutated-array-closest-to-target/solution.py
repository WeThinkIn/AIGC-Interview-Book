class Solution:
    def findBestValue(self, arr, target):
        arr.sort()
        left = target
        n = len(arr)
        for i, x in enumerate(arr):
            count = n - i
            if x * count >= left:
                q, r = divmod(left, count)
                return q + int(2 * r > count)
            left -= x
        return arr[-1]
