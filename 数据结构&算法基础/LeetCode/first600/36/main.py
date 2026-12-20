class Solution:
    def isValidSudoku(self, board: list[list[str]]) -> bool:
        rows, cols, boxes = [0] * 9, [0] * 9, [0] * 9
        for r, line in enumerate(board):
            for c, digit in enumerate(line):
                if digit == ".":
                    continue
                bit = 1 << (ord(digit) - 49)
                box = r // 3 * 3 + c // 3
                if bit & (rows[r] | cols[c] | boxes[box]):
                    return False
                rows[r] |= bit
                cols[c] |= bit
                boxes[box] |= bit
        return True
