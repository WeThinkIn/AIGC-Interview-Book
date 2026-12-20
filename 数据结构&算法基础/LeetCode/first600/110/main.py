class Solution:
    def isBalanced(self, root):
        if not root:
            return True
        stack = [(root, False)]
        heights = {}
        while stack:
            node, done = stack.pop()
            if done:
                a = heights.pop(node.left, 0)
                b = heights.pop(node.right, 0)
                if abs(a - b) > 1:
                    return False
                heights[node] = 1 + max(a, b)
            else:
                stack.append((node, True))
                if node.right:
                    stack.append((node.right, False))
                if node.left:
                    stack.append((node.left, False))
        return True
