class Solution:
    def maxLevelSum(self, root):
        best = float("-inf")
        level = 0
        q = [root]
        while q:
            level += 1
            total = 0
            nxt = []
            for p in q:
                total += p.val
                if p.left:
                    nxt.append(p.left)
                if p.right:
                    nxt.append(p.right)
            if total > best:
                best = total
                ans = level
            q = nxt
        return ans
