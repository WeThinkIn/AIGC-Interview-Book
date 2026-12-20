class Solution:
    def sumRootToLeaf(self, root):
        stack = [(root, 0)]
        total = 0
        while stack:
            node, x = stack.pop()
            x = (x << 1) | node.val
            if not node.left and not node.right:
                total += x
            if node.left:
                stack.append((node.left, x))
            if node.right:
                stack.append((node.right, x))
        return total
