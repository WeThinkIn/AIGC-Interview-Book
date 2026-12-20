class Solution:
    def deduceTree(self, preorder, inorder):
        if not preorder:
            return None
        root = TreeNode(preorder[0])
        stack = [root]
        pos = 0
        for i in range(1, len(preorder)):
            node = TreeNode(preorder[i])
            if stack[-1].val != inorder[pos]:
                stack[-1].left = node
            else:
                while stack and stack[-1].val == inorder[pos]:
                    parent = stack.pop()
                    pos += 1
                parent.right = node
            stack.append(node)
        return root
