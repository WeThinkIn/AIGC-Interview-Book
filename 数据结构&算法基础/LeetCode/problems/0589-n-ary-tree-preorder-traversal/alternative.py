class Solution:
    def preorder(self, root):
        if not root:
            return []
        ans = []
        stack = [iter([root])]
        while stack:
            node = next(stack[-1], None)
            if node is None:
                stack.pop()
            else:
                ans.append(node.val)
                if node.children:
                    stack.append(iter(node.children))
        return ans
