class Solution:
    def sumNumbers(self, root):
        if not root:
            return 0
        stack = [(root, 0)]
        total = 0
        while stack:
            node, value = stack.pop()
            value = value * 10 + node.val
            if node.left:
                stack.append((node.left, value))
            if node.right:
                stack.append((node.right, value))
            if not node.left and not node.right:
                total += value
        return total
