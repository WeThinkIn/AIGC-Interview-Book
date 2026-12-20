class Solution:
    def rightSideView(self, root):
        stack = [(root, 0)] if root else []
        result = []
        while stack:
            node, d = stack.pop()
            if len(result) == d:
                result.append(node.val)
            if node.left:
                stack.append((node.left, d + 1))
            if node.right:
                stack.append((node.right, d + 1))
        return result
