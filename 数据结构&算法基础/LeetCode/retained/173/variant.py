class BSTIterator:
    def __init__(self, root):
        self.values = self._traverse(root)
        self.pending = next(self.values, None)

    def _traverse(self, p):
        stack = []
        while p or stack:
            while p:
                stack.append(p)
                p = p.left
            p = stack.pop()
            yield p.val
            p = p.right

    def next(self):
        old = self.pending
        self.pending = next(self.values, None)
        return old

    def hasNext(self):
        return self.pending is not None
