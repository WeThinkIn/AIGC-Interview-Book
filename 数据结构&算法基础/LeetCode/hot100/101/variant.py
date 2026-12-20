from collections import deque


class Solution:
    def isSymmetric(self, root):
        if not root:
            return True
        q = deque([(root.left, root.right)])
        while q:
            a, b = q.popleft()
            if a is b:
                continue
            if a is None or b is None or a.val != b.val:
                return False
            q.append((a.left, b.right))
            q.append((a.right, b.left))
        return True
