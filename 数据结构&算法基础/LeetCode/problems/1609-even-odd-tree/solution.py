class Solution:
    def isEvenOddTree(self, root):
        layer = [root]
        odd = 1
        while layer:
            nxt = []
            prev = 0 if odd else float("inf")
            for p in layer:
                v = p.val
                if v % 2 != odd or (v <= prev if odd else v >= prev):
                    return False
                prev = v
                if p.left:
                    nxt.append(p.left)
                if p.right:
                    nxt.append(p.right)
            odd ^= 1
            layer = nxt
        return True
