class Solution:
    def minDepth(self, root):
        if not root:
            return 0
        best = float("inf")
        stack = [(root, 1)]
        while stack:
            p, level = stack.pop()
            while p and level < best:
                a, b = p.left, p.right
                if not a and not b:
                    best = level
                    break
                level += 1
                if a and b:
                    stack.append((b, level))
                p = a or b
        return best
