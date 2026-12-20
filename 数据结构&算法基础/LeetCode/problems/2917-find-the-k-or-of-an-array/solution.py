class Solution:
    def findKOr(self, nums, k):
        answer = 0
        for bit in range(31):
            mask = 1 << bit
            hits = 0
            for num in nums:
                if num & mask:
                    hits += 1
                    if hits == k:
                        answer |= mask
                        break
        return answer
