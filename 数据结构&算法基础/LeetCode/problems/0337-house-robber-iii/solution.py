class Solution:
    def rob(self, root):
        if not root:
            return 0
        stack = [(root, False)]
        values = []
        while stack:
            node, seen = stack.pop()
            if not node:
                values.append((0, 0))
            elif seen:
                ra, rb = values.pop()
                la, lb = values.pop()
                values.append((max(la, lb) + max(ra, rb), node.val + la + ra))
            else:
                stack.append((node, True))
                stack.append((node.right, False))
                stack.append((node.left, False))
        return max(values[0])
