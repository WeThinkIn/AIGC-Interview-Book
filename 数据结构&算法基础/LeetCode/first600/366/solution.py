class Solution:
    def findLeaves(self, root):
        if not root:
            return []
        q = [root]
        for p in q:
            if p.left:
                q.append(p.left)
            if p.right:
                q.append(p.right)
        rank = {}
        ans = []
        for p in reversed(q):
            h = max(rank.pop(p.left, -1), rank.pop(p.right, -1)) + 1
            if h == len(ans):
                ans.append([])
            ans[h].append(p.val)
            rank[p] = h
        return ans
