class Solution:
    def maxNumber(self, nums1, nums2, k):
        def take(nums, size):
            drop = len(nums) - size
            stack = []
            for x in nums:
                while drop and stack and stack[-1] < x:
                    stack.pop()
                    drop -= 1
                stack.append(x)
            return stack[:size]

        best = []
        for i in range(max(0, k - len(nums2)), min(k, len(nums1)) + 1):
            left = take(nums1, i)
            right = take(nums2, k - i)
            result = []
            while left and right:
                pick = left if left > right else right
                result.append(pick.pop(0))
            result.extend(left or right)
            if result > best:
                best = result
        return best
