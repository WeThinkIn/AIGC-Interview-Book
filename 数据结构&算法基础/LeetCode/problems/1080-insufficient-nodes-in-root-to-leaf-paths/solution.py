class Solution:
    def sufficientSubset(self, root, limit):
        todo = [(root, limit, False)]
        ok = {}
        while todo:
            p, need, done = todo.pop()
            if done:
                left = ok.pop(p.left, False)
                right = ok.pop(p.right, False)
                if not left:
                    p.left = None
                if not right:
                    p.right = None
                ok[p] = left or right
            elif not p.left and not p.right:
                ok[p] = p.val >= need
            else:
                todo.append((p, need, True))
                if p.right:
                    todo.append((p.right, need - p.val, False))
                if p.left:
                    todo.append((p.left, need - p.val, False))
        return root if ok[root] else None
