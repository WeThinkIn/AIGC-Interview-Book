class Solution:
    def mergeTrees(self, root1, root2):
        if not root1 or not root2:
            return root1 or root2
        todo = [(root1, root2)]
        while todo:
            p, q = todo.pop()
            p.val += q.val
            if p.left and q.left:
                todo.append((p.left, q.left))
            elif q.left:
                p.left = q.left
            if p.right and q.right:
                todo.append((p.right, q.right))
            elif q.right:
                p.right = q.right
        return root1
