class Solution:
    def zigzagLevelOrder(self, root):
        if not root:
            return []
        level, ans = [root], []
        while level:
            row = [node.val for node in level]
            if len(ans) & 1:
                row.reverse()
            ans.append(row)
            level = [
                child for node in level for child in (node.left, node.right) if child
            ]
        return ans
