class Solution:
    def countCombinations(self, pieces, positions):
        lines = [(1, 0), (-1, 0), (0, 1), (0, -1)]
        diags = [(1, 1), (1, -1), (-1, 1), (-1, -1)]
        choices = []
        for piece, (i, j) in zip(pieces, positions):
            moves = []
            for dx, dy in [(0, 0)] + (
                lines
                if piece == "rook"
                else diags
                if piece == "bishop"
                else lines + diags
            ):
                path = 0
                for t in range(1, 8):
                    x, y = i + t * dx, j + t * dy
                    if not 1 <= x <= 8 or not 1 <= y <= 8:
                        break
                    bit = 1 << ((t - 1) * 64 + (x - 1) * 8 + y - 1)
                    path |= bit
                    hold = path
                    for _ in range(t + 1, 8):
                        bit <<= 64
                        hold |= bit
                    moves.append(hold)
                    if dx == dy == 0:
                        break
            choices.append(moves)
        choices.sort(key=len)

        def count(i, used):
            if i + 1 == len(choices):
                return sum(not used & m for m in choices[i])
            return sum(count(i + 1, used | m) for m in choices[i] if not used & m)

        return count(0, 0)
