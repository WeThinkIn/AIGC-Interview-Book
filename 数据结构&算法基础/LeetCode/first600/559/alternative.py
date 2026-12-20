class Solution:
    def maxDepth(self, root):
        level = [root] if root else []
        depth = 0
        while level:
            nxt = []
            for x in level:
                if x.children:
                    nxt.extend(x.children)
            depth += 1
            level = nxt
        return depth
