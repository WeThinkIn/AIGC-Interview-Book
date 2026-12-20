class Solution:
    def equationsPossible(self, equations):
        parent = {c: c for c in "abcdefghijklmnopqrstuvwxyz"}

        def root(x):
            while x != parent[x]:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        for a, op, _, b in equations:
            if op == "=":
                parent[root(a)] = root(b)
        return all(op == "=" or root(a) != root(b) for a, op, _, b in equations)
