class Solution:
    def sortedArrayToBST(self, nums):
        if not nums:
            return None
        root = TreeNode(0)
        stack = [(root, 0, len(nums) - 1)]
        while stack:
            p, lo, hi = stack.pop()
            mid = (lo + hi) // 2
            p.val = nums[mid]
            if lo < mid:
                p.left = TreeNode(0)
                stack.append((p.left, lo, mid - 1))
            if mid < hi:
                p.right = TreeNode(0)
                stack.append((p.right, mid + 1, hi))
        return root
