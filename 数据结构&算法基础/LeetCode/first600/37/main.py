class Solution:
    def solveSudoku(self, board: list[list[str]]) -> None:
        full = (1 << 9) - 1
        rows, cols, boxes = [0] * 9, [0] * 9, [0] * 9
        empty = []
        for r, line in enumerate(board):
            for c, ch in enumerate(line):
                b = r // 3 * 3 + c // 3
                if ch == ".":
                    empty.append((r, c, b))
                else:
                    mask = 1 << (ord(ch) - 49)
                    rows[r] |= mask
                    cols[c] |= mask
                    boxes[b] |= mask

        def search(start):
            if start == len(empty):
                return True
            best, fewest = start, 10
            for i in range(start, len(empty)):
                r, c, b = empty[i]
                choices = full & ~(rows[r] | cols[c] | boxes[b])
                count = choices.bit_count()
                if count < fewest:
                    best, fewest = i, count
                    if count < 2:
                        break
            if fewest == 0:
                return False
            empty[start], empty[best] = empty[best], empty[start]
            r, c, b = empty[start]
            choices = full & ~(rows[r] | cols[c] | boxes[b])
            while choices:
                bit = choices & -choices
                choices ^= bit
                rows[r] |= bit
                cols[c] |= bit
                boxes[b] |= bit
                board[r][c] = str(bit.bit_length())
                if search(start + 1):
                    return True
                rows[r] ^= bit
                cols[c] ^= bit
                boxes[b] ^= bit
            board[r][c] = "."
            empty[start], empty[best] = empty[best], empty[start]
            return False

        search(0)
