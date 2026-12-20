class Solution:
    def findFrequentTreeSum(self, root):
        freq = {}

        def combine(v, a, b):
            s = v + a + b
            freq[s] = freq.get(s, 0) + 1
            return s

        def rest(p):
            stack = [(p, False)]
            values = []
            while stack:
                x, seen = stack.pop()
                if not x:
                    values.append(0)
                elif seen:
                    right = values.pop()
                    values.append(combine(x.val, values.pop(), right))
                else:
                    stack.extend(((x, True), (x.right, False), (x.left, False)))
            return values[0]

        def dfs(p, h):
            if not p:
                return 0
            if h == 256:
                return rest(p)
            a = dfs(p.left, h + 1) if p.left else 0
            b = dfs(p.right, h + 1) if p.right else 0
            return combine(p.val, a, b)

        dfs(root, 0)
        best = max(freq.values(), default=0)
        return [s for s, c in freq.items() if c == best]
