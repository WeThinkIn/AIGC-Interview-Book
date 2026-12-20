class Solution:
    def wiggleSort(self, nums):
        counts = [0] * 5001
        for x in nums:
            counts[x] += 1
        v = 5000
        for start in (1, 0):
            for i in range(start, len(nums), 2):
                while not counts[v]:
                    v -= 1
                nums[i] = v
                counts[v] -= 1
