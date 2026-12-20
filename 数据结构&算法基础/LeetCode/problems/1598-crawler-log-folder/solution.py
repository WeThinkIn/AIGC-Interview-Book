class Solution:
    def minOperations(self, logs):
        depth = 0
        for action in logs:
            if action == "../":
                depth = max(depth - 1, 0)
            elif action != "./":
                depth += 1
        return depth
