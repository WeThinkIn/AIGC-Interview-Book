class Solution:
    def findKthLargest(self, nums: list[int], k: int) -> int:
        target = len(nums) - k
        left, right = 0, len(nums) - 1
        while left <= right:
            middle = (left + right) >> 1
            a, b, c = nums[left], nums[middle], nums[right]
            if a > b:
                a, b = b, a
            if b > c:
                b, c = c, b
            if a > b:
                a, b = b, a
            pivot = b
            low, scan, high = left, left, right
            while scan <= high:
                value = nums[scan]
                if value < pivot:
                    nums[low], nums[scan] = value, nums[low]
                    low += 1
                    scan += 1
                elif value > pivot:
                    nums[scan], nums[high] = nums[high], value
                    high -= 1
                else:
                    scan += 1
            if target < low:
                right = low - 1
            elif target > high:
                left = high + 1
            else:
                return pivot
