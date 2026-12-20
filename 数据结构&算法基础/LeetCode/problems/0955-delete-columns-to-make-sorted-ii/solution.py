class Solution:
    def minDeletionSize(self, strs):
        pending = list(range(len(strs) - 1))
        removed = 0
        for col in zip(*strs):
            if any(col[i] > col[i + 1] for i in pending):
                removed += 1
            else:
                pending = [i for i in pending if col[i] == col[i + 1]]
                if not pending:
                    break
        return removed
