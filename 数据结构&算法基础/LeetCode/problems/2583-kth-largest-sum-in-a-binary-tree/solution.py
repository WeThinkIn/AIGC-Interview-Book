from heapq import heappush, heapreplace


class Solution:
    def kthLargestLevelSum(self, root, k):
        level = [root]
        q = []
        while level:
            nxt = []
            total = 0
            for x in level:
                total += x.val
                if x.left:
                    nxt.append(x.left)
                if x.right:
                    nxt.append(x.right)
            if len(q) < k:
                heappush(q, total)
            elif total > q[0]:
                heapreplace(q, total)
            level = nxt
        return q[0] if len(q) == k else -1
