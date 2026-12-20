class Solution:
    def isValidSudoku(self, board: list[list[str]]) -> bool:
        seen = set()
        for r, row in enumerate(board):
            for c, value in enumerate(row):
                if value == ".":
                    continue
                items = ((r, value), (value, c), (r // 3, c // 3, value))
                size = len(seen)
                seen.update(items)
                if len(seen) != size + 3:
                    return False
        return True
