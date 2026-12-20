class Solution:
    def largestValues(self, root):
        if not root:
            return []
        out = []
        level = [root]
        while level:
            best = level[0].val
            nxt = []
            for x in level:
                if x.val > best:
                    best = x.val
                if x.left:
                    nxt.append(x.left)
                if x.right:
                    nxt.append(x.right)
            out.append(best)
            level = nxt
        return out
