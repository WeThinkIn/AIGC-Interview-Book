class Solution:
    def bestRotation(self, nums):
        n = len(nums)
        changes = [0] * n
        for i, x in enumerate(nums):
            changes[(i - x + 1) % n] -= 1
        best = score = index = 0
        for k in range(1, n):
            score += 1 + changes[k]
            if score > best:
                best, index = score, k
        return index
