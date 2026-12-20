class Solution:
    def sumOfLeftLeaves(self, root):
        if not root:
            return 0
        stack = [root]
        total = 0
        while stack:
            node = stack.pop()
            if node.left:
                child = node.left
                if not child.left and not child.right:
                    total += child.val
                else:
                    stack.append(child)
            if node.right:
                stack.append(node.right)
        return total
