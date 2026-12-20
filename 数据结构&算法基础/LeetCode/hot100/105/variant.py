class Solution:
    def buildTree(self, preorder, inorder):
        if not preorder:
            return None
        idx = {x: i for i, x in enumerate(inorder)}
        root = TreeNode(preorder[0])
        todo = [(root, 0, 0, len(inorder))]
        while todo:
            p, start, lo, hi = todo.pop()
            mid = idx[p.val]
            if mid + 1 < hi:
                j = start + mid - lo + 1
                p.right = TreeNode(preorder[j])
                todo.append((p.right, j, mid + 1, hi))
            if lo < mid:
                p.left = TreeNode(preorder[start + 1])
                todo.append((p.left, start + 1, lo, mid))
        return root
