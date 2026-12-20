class Solution:
    def largestDivisibleSubset(self, nums):
        nums.sort()
        size = [1] * len(nums)
        prev = [-1] * len(nums)
        best = 0
        for i, x in enumerate(nums):
            for j in range(i - 1, -1, -1):
                if size[j] >= size[i] and x % nums[j] == 0:
                    size[i] = size[j] + 1
                    prev[i] = j
                    if size[i] > size[best]:
                        break
            if size[i] > size[best]:
                best = i
        out = []
        while best >= 0:
            out.append(nums[best])
            best = prev[best]
        return out
