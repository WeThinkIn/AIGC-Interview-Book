class Solution:
    def arrayNesting(self, nums):
        best = 0
        for i in range(len(nums)):
            count = 0
            while nums[i] >= 0:
                nxt = nums[i]
                nums[i] = ~nxt
                i = nxt
                count += 1
            if count > best:
                best = count
        for j, x in enumerate(nums):
            nums[j] = ~x
        return best
