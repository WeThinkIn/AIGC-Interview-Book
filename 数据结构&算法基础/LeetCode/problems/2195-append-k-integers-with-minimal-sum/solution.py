class Solution:
    def minimalKSum(self, nums, k):
        end = k
        removed = 0
        for x in sorted(set(nums)):
            if x > end:
                break
            end += 1
            removed += x
        return end * (end + 1) // 2 - removed
