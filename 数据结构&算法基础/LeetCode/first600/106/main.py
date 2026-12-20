class Solution:
    def buildTree(self, inorder, postorder):
        if not postorder:
            return None
        root = TreeNode(postorder[-1])
        stack = [root]
        i = len(inorder) - 1
        for j in range(len(postorder) - 2, -1, -1):
            node = TreeNode(postorder[j])
            if stack[-1].val != inorder[i]:
                stack[-1].right = node
            else:
                while stack and stack[-1].val == inorder[i]:
                    parent = stack.pop()
                    i -= 1
                parent.left = node
            stack.append(node)
        return root
