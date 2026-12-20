class Solution:
    def calculateDepth(self, root):
        if not root:
            return 0
        stack = [(root, 1)]
        depth = 0
        while stack:
            node, d = stack.pop()
            if d > depth:
                depth = d
            if node.left:
                stack.append((node.left, d + 1))
            if node.right:
                stack.append((node.right, d + 1))
        return depth
