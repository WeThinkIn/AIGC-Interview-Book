class Solution:
    def minDepth(self, root):
        if not root:
            return 0
        level, depth = [root], 1
        while level:
            following = []
            for node in level:
                if node.left is None and node.right is None:
                    return depth
                if node.left:
                    following.append(node.left)
                if node.right:
                    following.append(node.right)
            level = following
            depth += 1
