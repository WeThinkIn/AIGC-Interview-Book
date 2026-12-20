class Solution:
    def diameterOfBinaryTree(self, root):
        best = 0
        stack = [(root, False)] if root else []
        heights = {}
        while stack:
            node, done = stack.pop()
            if not done:
                stack.append((node, True))
                if node.right:
                    stack.append((node.right, False))
                if node.left:
                    stack.append((node.left, False))
                continue
            left = heights.pop(node.left, 0)
            right = heights.pop(node.right, 0)
            best = max(best, left + right)
            heights[node] = 1 + max(left, right)
        return best
