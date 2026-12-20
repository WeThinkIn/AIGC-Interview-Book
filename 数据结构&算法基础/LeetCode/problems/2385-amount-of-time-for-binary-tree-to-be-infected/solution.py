from collections import defaultdict


class Solution:
    def amountOfTime(self, root, start):
        adj = defaultdict(list)
        q = [root]
        for node in q:
            for child in (node.left, node.right):
                if child:
                    adj[node.val].append(child.val)
                    adj[child.val].append(node.val)
                    q.append(child)
        q = [(start, None, 0)]
        time = 0
        for x, parent, time in q:
            for y in adj[x]:
                if y != parent:
                    q.append((y, x, time + 1))
        return time
