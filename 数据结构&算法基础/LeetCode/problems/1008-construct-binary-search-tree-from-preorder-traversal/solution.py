class Solution:
    def bstFromPreorder(self, preorder):
        root = TreeNode(preorder[0])
        stack = [root]
        for i in range(1, len(preorder)):
            x = preorder[i]
            node = TreeNode(x)
            if x < stack[-1].val:
                stack[-1].left = node
            else:
                while stack and stack[-1].val < x:
                    p = stack.pop()
                p.right = node
            stack.append(node)
        return root
