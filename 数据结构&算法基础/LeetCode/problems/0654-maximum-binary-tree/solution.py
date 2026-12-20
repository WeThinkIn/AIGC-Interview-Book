class Solution:
    def constructMaximumBinaryTree(self, nums):
        stack = []
        for x in nums:
            p = TreeNode(x)
            while stack and stack[-1].val < x:
                p.left = stack.pop()
            if stack:
                stack[-1].right = p
            stack.append(p)
        return stack[0]
