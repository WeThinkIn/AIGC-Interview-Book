class Solution:
    def averageOfLevels(self, root):
        level = [root]
        ans = []
        while level:
            following = []
            total = 0
            for p in level:
                total += p.val
                if p.left:
                    following.append(p.left)
                if p.right:
                    following.append(p.right)
            ans.append(total / len(level))
            level = following
        return ans
