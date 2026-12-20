class Solution:
    def inorderSuccessor(self, root, p):
        answer = None
        while root:
            if root.val > p.val:
                answer = root
                root = root.left
            else:
                root = root.right
        return answer
