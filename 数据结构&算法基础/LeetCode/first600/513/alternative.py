class Solution:
    def findBottomLeftValue(self, root):
        level = [root]
        while True:
            nxt = []
            for p in level:
                if p.left:
                    nxt.append(p.left)
                if p.right:
                    nxt.append(p.right)
            if not nxt:
                return level[0].val
            level = nxt
