class Solution:
    def diameterOfBinaryTree(self, root):
        best = 0

        def deep(root):
            nonlocal best
            stack = [(root, False)]
            vals = []
            while stack:
                p, done = stack.pop()
                if done:
                    b = vals.pop() if p.right else 0
                    a = vals.pop() if p.left else 0
                    if a + b > best:
                        best = a + b
                    vals.append(1 + (a if a > b else b))
                else:
                    stack.append((p, True))
                    if p.right:
                        stack.append((p.right, False))
                    if p.left:
                        stack.append((p.left, False))
            return vals[0]

        def dfs(p, d):
            nonlocal best
            if d == 256:
                return deep(p)
            a = dfs(p.left, d + 1) if p.left else 0
            b = dfs(p.right, d + 1) if p.right else 0
            if a + b > best:
                best = a + b
            return 1 + (a if a > b else b)

        if root:
            dfs(root, 0)
        return best
