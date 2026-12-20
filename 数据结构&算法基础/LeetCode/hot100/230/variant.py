class Solution:
    def kthSmallest(self, root, k: int):
        answer = None
        while root:
            if root.left:
                p = root.left
                while p.right and p.right is not root:
                    p = p.right
                if not p.right:
                    p.right = root
                    root = root.left
                    continue
                p.right = None
            k -= 1
            if k == 0:
                answer = root.val
            root = root.right
        return answer
