class Solution:
    def rob(self, root):
        def deep(root):
            todo = [(root, False)]
            values = []
            while todo:
                p, seen = todo.pop()
                if p is None:
                    values.append((0, 0))
                elif seen:
                    c, d = values.pop()
                    a, b = values.pop()
                    values.append((b + d, max(b + d, p.val + a + c)))
                else:
                    todo.extend(((p, True), (p.right, False), (p.left, False)))
            return values[0]

        def visit(p, h):
            if not p:
                return 0, 0
            if h == 256:
                return deep(p)
            a, b = visit(p.left, h + 1)
            c, d = visit(p.right, h + 1)
            skip = b + d
            take = p.val + a + c
            return skip, take if take > skip else skip

        return visit(root, 0)[1]
