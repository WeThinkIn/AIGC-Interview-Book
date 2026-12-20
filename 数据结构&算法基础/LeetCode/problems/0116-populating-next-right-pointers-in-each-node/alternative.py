class Solution:
    def connect(self, root):
        if not root:
            return None
        level = [root]
        while level and level[0].left:
            nxt = []
            for p in level:
                nxt.extend((p.left, p.right))
            for i in range(len(nxt) - 1):
                nxt[i].next = nxt[i + 1]
            nxt[-1].next = None
            level = nxt
        return root
