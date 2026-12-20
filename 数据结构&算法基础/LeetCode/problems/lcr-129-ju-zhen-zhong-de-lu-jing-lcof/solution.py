from collections import Counter


class Solution:
    def wordPuzzle(self, board, word):
        m, n = len(board), len(board[0])
        if len(word) > m * n:
            return False
        counts = Counter(ch for row in board for ch in row)
        if Counter(word) - counts:
            return False
        if counts[word[0]] > counts[word[-1]]:
            word = word[::-1]

        def search(r, c, k):
            if board[r][c] != word[k]:
                return False
            if k + 1 == len(word):
                return True
            board[r][c] = None
            ok = (
                (r > 0 and search(r - 1, c, k + 1))
                or (r + 1 < m and search(r + 1, c, k + 1))
                or (c > 0 and search(r, c - 1, k + 1))
                or (c + 1 < n and search(r, c + 1, k + 1))
            )
            board[r][c] = word[k]
            return ok

        return any(search(i, j, 0) for i in range(m) for j in range(n))
