class Solution:
    def pathSum(self, root, targetSum):
        prefixes = {0: 1}
        result = 0
        stack = [(root, 0, False)] if root else []
        while stack:
            node, total, leave = stack.pop()
            if leave:
                prefixes[total] -= 1
                if prefixes[total] == 0:
                    del prefixes[total]
                continue
            total += node.val
            result += prefixes.get(total - targetSum, 0)
            prefixes[total] = prefixes.get(total, 0) + 1
            stack.append((node, total, True))
            if node.right:
                stack.append((node.right, total, False))
            if node.left:
                stack.append((node.left, total, False))
        return result
