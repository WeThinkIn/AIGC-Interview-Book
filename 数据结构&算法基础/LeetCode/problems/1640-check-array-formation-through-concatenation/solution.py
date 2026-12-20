class Solution:
    def canFormArray(self, arr, pieces):
        blocks = {row[0]: row for row in pieces}
        i = 0
        while i < len(arr):
            row = blocks.get(arr[i])
            if row is None:
                return False
            for x in row:
                if i >= len(arr) or arr[i] != x:
                    return False
                i += 1
        return True
