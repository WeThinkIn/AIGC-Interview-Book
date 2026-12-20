class Solution:
    def findTargetNode(self, root, cnt):
        stack = []
        while root or stack:
            while root:
                stack.append(root)
                root = root.right
            root = stack.pop()
            cnt -= 1
            if cnt == 0:
                return root.val
            root = root.left
