class Solution:
    def largestDivisibleSubset(self, nums):
        nums.sort()
        n = len(nums)
        size = [1] * n
        prev = [-1] * n
        best = 0
        for i, x in enumerate(nums):
            for j in range(i):
                if size[j] >= size[i] and x % nums[j] == 0:
                    size[i] = size[j] + 1
                    prev[i] = j
            if size[i] > size[best]:
                best = i
        path = []
        while best >= 0:
            path.append(nums[best])
            best = prev[best]
        return path[::-1]
