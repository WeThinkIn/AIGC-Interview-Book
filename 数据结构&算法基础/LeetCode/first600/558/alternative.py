class Solution:
    def intersect(self, quadTree1, quadTree2):
        a, b = quadTree1, quadTree2
        if a.isLeaf:
            return a if a.val else b
        if b.isLeaf:
            return b if b.val else a
        merge = self.intersect
        tl = merge(a.topLeft, b.topLeft)
        tr = merge(a.topRight, b.topRight)
        bl = merge(a.bottomLeft, b.bottomLeft)
        br = merge(a.bottomRight, b.bottomRight)
        if (
            tl.isLeaf
            and tr.isLeaf
            and bl.isLeaf
            and br.isLeaf
            and tl.val == tr.val == bl.val == br.val
        ):
            return tl
        return Node(True, False, tl, tr, bl, br)
