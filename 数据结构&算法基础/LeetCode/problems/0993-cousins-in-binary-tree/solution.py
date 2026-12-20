class Solution:
    def isCousins(self, root, x, y):
        q = [root]
        while q:
            a = b = None
            nxt = []
            for p in q:
                for child in (p.left, p.right):
                    if child:
                        if child.val == x:
                            a = p
                        if child.val == y:
                            b = p
                        nxt.append(child)
            if a or b:
                return a is not None and b is not None and a is not b
            q = nxt
        return False
