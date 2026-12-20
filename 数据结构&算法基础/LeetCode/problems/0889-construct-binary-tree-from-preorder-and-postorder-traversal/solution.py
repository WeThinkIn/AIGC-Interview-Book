class Solution:
    def constructFromPrePost(self, preorder, postorder):
        root = TreeNode(preorder[0])
        path = [root]
        j = 0
        for x in preorder[1:]:
            while path[-1].val == postorder[j]:
                path.pop()
                j += 1
            parent = path[-1]
            child = TreeNode(x)
            if not parent.left:
                parent.left = child
            else:
                parent.right = child
            path.append(child)
        return root
