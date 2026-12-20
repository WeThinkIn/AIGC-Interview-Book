class Solution:
    def beautifulArray(self, n):
        arr = [1]
        while len(arr) < n:
            arr = [2 * x - 1 for x in arr if 2 * x - 1 <= n] + [
                2 * x for x in arr if 2 * x <= n
            ]
        return arr
