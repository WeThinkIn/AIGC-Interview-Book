class Solution:
    def duplicateZeros(self, arr):
        j = len(arr) + arr.count(0) - 1
        for i in range(len(arr) - 1, -1, -1):
            x = arr[i]
            if j < len(arr):
                arr[j] = x
            j -= 1
            if x == 0:
                if j < len(arr):
                    arr[j] = 0
                j -= 1
