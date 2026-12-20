from collections import Counter


class Solution:
    def exist(self, board, word):
        m, n = len(board), len(board[0])
        if len(word) > m * n:
            return False
        cells = {}
        adj = []
        for r, row in enumerate(board):
            for c, ch in enumerate(row):
                i = r * n + c
                b = 1 << i
                cells[ch] = cells.get(ch, 0) | b
                edges = 0
                if r:
                    edges |= b >> n
                if r + 1 < m:
                    edges |= b << n
                if c:
                    edges |= b >> 1
                if c + 1 < n:
                    edges |= b << 1
                adj.append(edges)
        for letter, num in Counter(word).items():
            if cells.get(letter, 0).bit_count() < num:
                return False
        if cells[word[0]].bit_count() > cells[word[-1]].bit_count():
            word = word[::-1]
        allowed = [cells[x] for x in word]

        def search(options, k, used):
            if k + 1 == len(allowed):
                return options != 0
            while options:
                step = options & -options
                options ^= step
                following = adj[step.bit_length() - 1] & allowed[k + 1] & ~used
                if following and search(following, k + 1, used | step):
                    return True
            return False

        return search(allowed[0], 0, 0)
