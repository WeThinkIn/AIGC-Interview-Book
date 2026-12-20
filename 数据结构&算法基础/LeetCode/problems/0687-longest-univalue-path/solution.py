class Solution:
    def longestUnivaluePath(self, root):
        if not root:
            return 0
        stack = [(root, False)]
        down = {}
        best = 0
        while stack:
            node, done = stack.pop()
            if not done:
                stack.append((node, True))
                if node.left:
                    stack.append((node.left, False))
                if node.right:
                    stack.append((node.right, False))
            else:
                l = down.pop(node.left, 0) + 1
                r = down.pop(node.right, 0) + 1
                if not node.left or node.left.val != node.val:
                    l = 0
                if not node.right or node.right.val != node.val:
                    r = 0
                best = max(best, l + r)
                down[node] = max(l, r)
        return best
