class Solution:
    def flatten(self, root) -> None:
        stack = [root] if root else []
        while stack:
            p = stack.pop()
            if p.right:
                stack.append(p.right)
            if p.left:
                stack.append(p.left)
            p.left = None
            p.right = stack[-1] if stack else None
