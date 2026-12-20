class Solution:
    def subtreeWithAllDeepest(self, root):
        def solve(p):
            if not p:
                return 0, None
            a, x = solve(p.left)
            b, y = solve(p.right)
            if a == b:
                return a + 1, p
            return (a + 1, x) if a > b else (b + 1, y)

        return solve(root)[1]
