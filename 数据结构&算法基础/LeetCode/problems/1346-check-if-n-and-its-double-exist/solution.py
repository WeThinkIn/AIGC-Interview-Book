class Solution:
    def checkIfExist(self, arr):
        seen = set()
        for x in arr:
            if x * 2 in seen or (x % 2 == 0 and x // 2 in seen):
                return True
            seen.add(x)
        return False
