class Solution:
    def arrayNesting(self, nums):
        seen = bytearray(len(nums))
        best = 0
        remaining = len(nums)
        for i, flag in enumerate(seen):
            if flag:
                continue
            k = 0
            while not seen[i]:
                seen[i] = 1
                i = nums[i]
                k += 1
            remaining -= k
            if k > best:
                best = k
            if best >= remaining:
                break
        return best
