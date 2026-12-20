class Solution:
    def numColor(self, root):
        colors = set()
        stack = [root] if root else []
        while stack:
            p = stack.pop()
            colors.add(p.val)
            if p.left:
                stack.append(p.left)
            if p.right:
                stack.append(p.right)
        return len(colors)
