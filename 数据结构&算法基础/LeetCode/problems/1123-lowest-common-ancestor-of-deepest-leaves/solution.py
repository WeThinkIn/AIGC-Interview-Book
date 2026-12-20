class Solution:
    def lcaDeepestLeaves(self, root):
        stack = [(root, False)]
        levels = {}
        while stack:
            p, done = stack.pop()
            if not done:
                stack.append((p, True))
                if p.left:
                    stack.append((p.left, False))
                if p.right:
                    stack.append((p.right, False))
            else:
                l, a = levels.pop(p.left, (0, None))
                r, b = levels.pop(p.right, (0, None))
                levels[p] = (1 + max(l, r), p if l == r else a if l > r else b)
        return levels[root][1]
