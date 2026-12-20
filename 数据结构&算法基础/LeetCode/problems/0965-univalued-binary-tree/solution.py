class Solution:
    def isUnivalTree(self, root):
        stack = [root]
        while stack:
            p = stack.pop()
            if p.val != root.val:
                return False
            if p.left:
                stack.append(p.left)
            if p.right:
                stack.append(p.right)
        return True
