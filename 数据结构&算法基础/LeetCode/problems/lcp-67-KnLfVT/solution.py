class Solution:
    def expandBinaryTree(self, root):
        if root is None:
            return None
        stack = [root]
        while stack:
            p = stack.pop()
            if p.left:
                stack.append(p.left)
                p.left = TreeNode(-1, p.left, None)
            if p.right:
                stack.append(p.right)
                p.right = TreeNode(-1, None, p.right)
        return root
