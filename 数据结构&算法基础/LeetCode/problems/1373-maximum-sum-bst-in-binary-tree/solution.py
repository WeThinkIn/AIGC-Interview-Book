class Solution:
    def maxSumBST(self, root):
        inf = float("inf")
        states = {None: (inf, -inf, 0)}
        todo = [(root, False)]
        ans = 0
        while todo:
            node, done = todo.pop()
            if not done:
                todo.append((node, True))
                if node.right:
                    todo.append((node.right, False))
                if node.left:
                    todo.append((node.left, False))
                continue
            a, b, s = states.pop(node.left) if node.left else states[None]
            c, d, t = states.pop(node.right) if node.right else states[None]
            x = node.val
            if b < x < c:
                total = x + s + t
                ans = max(ans, total)
                states[node] = (min(a, x), max(d, x), total)
            else:
                states[node] = (-inf, inf, 0)
        return ans
