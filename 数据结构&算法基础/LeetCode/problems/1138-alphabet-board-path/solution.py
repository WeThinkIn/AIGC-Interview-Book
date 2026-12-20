class Solution:
    def alphabetBoardPath(self, target):
        x = y = 0
        moves = []
        for c in target:
            i, j = divmod(ord(c) - 97, 5)
            moves.append(
                "U" * (x - i) + "L" * (y - j) + "D" * (i - x) + "R" * (j - y) + "!"
            )
            x, y = i, j
        return "".join(moves)
