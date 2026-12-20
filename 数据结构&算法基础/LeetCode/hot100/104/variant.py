class Solution:
    def maxDepth(self, root):
        level = [root] if root else []
        depth = 0
        while level:
            children = []
            for p in level:
                if p.left:
                    children.append(p.left)
                if p.right:
                    children.append(p.right)
            depth += 1
            level = children
        return depth
