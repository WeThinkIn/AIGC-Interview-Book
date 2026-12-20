from collections import deque


class Solution:
    def invertTree(self, root):
        if not root:
            return None
        q = deque([root])
        while q:
            p = q.popleft()
            p.left, p.right = p.right, p.left
            if p.left:
                q.append(p.left)
            if p.right:
                q.append(p.right)
        return root
