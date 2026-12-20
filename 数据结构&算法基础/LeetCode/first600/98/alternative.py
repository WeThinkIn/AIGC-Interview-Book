class Solution:
    def isValidBST(self, root):
        stack = [(root, None, None)]
        while stack:
            node, lo, hi = stack.pop()
            x = node.val
            if (lo is not None and x <= lo) or (hi is not None and x >= hi):
                return False
            if node.right:
                stack.append((node.right, x, hi))
            if node.left:
                stack.append((node.left, lo, x))
        return True
