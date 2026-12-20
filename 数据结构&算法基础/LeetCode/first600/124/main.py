class Solution:
    def maxPathSum(self, root):
        best = root.val
        gain = {}
        stack = [(root, False)]
        while stack:
            node, done = stack.pop()
            if not done:
                stack.append((node, True))
                if node.right:
                    stack.append((node.right, False))
                if node.left:
                    stack.append((node.left, False))
                continue
            left = max(0, gain.pop(node.left, 0))
            right = max(0, gain.pop(node.right, 0))
            best = max(best, node.val + left + right)
            gain[node] = node.val + max(left, right)
        return best
