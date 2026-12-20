class Solution:
    def zigzagLevelOrder(self, root):
        if not root:
            return []
        level, result = [root], []
        while level:
            row, following = [], []
            for node in level:
                row.append(node.val)
                if node.left:
                    following.append(node.left)
                if node.right:
                    following.append(node.right)
            if len(result) & 1:
                row.reverse()
            result.append(row)
            level = following
        return result
