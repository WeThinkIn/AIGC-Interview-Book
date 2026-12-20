class Solution:
    def getStrongest(self, arr, k):
        arr.sort()
        mid = arr[(len(arr) - 1) // 2]
        l, r = 0, len(arr) - 1
        out = []
        for _ in range(k):
            if mid - arr[l] > arr[r] - mid:
                out.append(arr[l])
                l += 1
            else:
                out.append(arr[r])
                r -= 1
        return out
