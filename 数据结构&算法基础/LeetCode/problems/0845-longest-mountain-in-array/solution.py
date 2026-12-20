class Solution:
    def longestMountain(self, arr):
        up = down = best = 0
        for i in range(1, len(arr)):
            if arr[i] > arr[i - 1]:
                if down:
                    up = down = 0
                up += 1
            elif arr[i] < arr[i - 1] and up:
                down += 1
                best = max(best, up + down + 1)
            else:
                up = down = 0
        return best
