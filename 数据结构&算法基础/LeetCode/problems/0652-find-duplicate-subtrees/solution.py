class Solution:
    def findDuplicateSubtrees(self, root):
        if not root:
            return []
        ids = {None: 0}
        labels = {}
        counts = [0]
        duplicates = []
        stack = [(root, False)]
        while stack:
            node, done = stack.pop()
            if done:
                key = (node.val, ids[node.left], ids[node.right])
                code = labels.setdefault(key, len(labels) + 1)
                if code == len(counts):
                    counts.append(0)
                counts[code] += 1
                if counts[code] == 2:
                    duplicates.append(node)
                ids[node] = code
            else:
                stack.append((node, True))
                if node.right:
                    stack.append((node.right, False))
                if node.left:
                    stack.append((node.left, False))
        return duplicates
