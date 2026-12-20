class Solution:
    def hasPathSum(self, root, targetSum):
        if not root:
            return False
        stack = []
        node, total = root, 0
        while True:
            total += node.val
            if node.left:
                if node.right:
                    stack.append((node.right, total))
                node = node.left
            elif node.right:
                node = node.right
            elif total == targetSum:
                return True
            elif stack:
                node, total = stack.pop()
            else:
                return False
