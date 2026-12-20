class Solution:
    def hasPathSum(self, root, targetSum):
        if not root:
            return False
        stack = [(root, targetSum)]
        while stack:
            node, rest = stack.pop()
            rest -= node.val
            if not node.left and not node.right and rest == 0:
                return True
            if node.right:
                stack.append((node.right, rest))
            if node.left:
                stack.append((node.left, rest))
        return False
