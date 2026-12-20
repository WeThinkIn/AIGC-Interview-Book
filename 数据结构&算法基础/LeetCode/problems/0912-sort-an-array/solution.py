class Solution:
    def sortArray(self, nums):
        def sink(i, end):
            v = nums[i]
            j = 2 * i + 1
            while j < end:
                if j + 1 < end and nums[j] < nums[j + 1]:
                    j += 1
                if v >= nums[j]:
                    break
                nums[i] = nums[j]
                i = j
                j = i * 2 + 1
            nums[i] = v

        n = len(nums)
        for i in range(n // 2 - 1, -1, -1):
            sink(i, n)
        for end in range(n - 1, 0, -1):
            nums[0], nums[end] = nums[end], nums[0]
            sink(0, end)
        return nums
