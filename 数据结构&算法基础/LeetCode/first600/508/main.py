from collections import Counter


class Solution:
    def findFrequentTreeSum(self, root):
        if not root:
            return []
        todo = [(root, False)]
        sums = {}
        freq = Counter()
        while todo:
            node, done = todo.pop()
            if done:
                s = node.val + sums.pop(node.left, 0) + sums.pop(node.right, 0)
                freq[s] += 1
                sums[node] = s
            else:
                todo.append((node, True))
                if node.right:
                    todo.append((node.right, False))
                if node.left:
                    todo.append((node.left, False))
        top = max(freq.values())
        return [s for s, k in freq.items() if k == top]
