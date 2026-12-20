class Solution:
    def canThreePartsEqualSum(self, arr):
        total = sum(arr)
        if total % 3:
            return False
        goal = total // 3
        parts = acc = 0
        for i in range(len(arr) - 1):
            acc += arr[i]
            if acc == goal:
                parts += 1
                if parts == 2:
                    return True
                acc = 0
        return False
