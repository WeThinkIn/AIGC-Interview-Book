class Solution:
    def containsPattern(self, arr, m, k):
        need = (k - 1) * m
        run = 0
        for i in range(m, len(arr)):
            if arr[i] == arr[i - m]:
                run += 1
                if run == need:
                    return True
            else:
                run = 0
        return False
