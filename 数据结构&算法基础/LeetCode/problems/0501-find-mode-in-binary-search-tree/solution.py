class Solution:
    def findMode(self, root):
        def values():
            p = root
            while p:
                if p.left:
                    before = p.left
                    while before.right and before.right is not p:
                        before = before.right
                    if not before.right:
                        before.right = p
                        p = p.left
                        continue
                    before.right = None
                yield p.val
                p = p.right

        def counts():
            last, length = None, 0
            for value in values():
                if length and value != last:
                    yield last, length
                    length = 0
                last, length = value, length + 1
            if length:
                yield last, length

        best = max((n for _, n in counts()), default=0)
        return [v for v, n in counts() if n == best]
