from collections import Counter


class Solution:
    def findWords(self, board, words):
        h, w = len(board), len(board[0])
        available = Counter(ch for row in board for ch in row)
        root = {}
        for word in words:
            if Counter(word) - available:
                continue
            node = root
            for ch in word:
                node = node.setdefault(ch, {})
            node[None] = word
        out = []

        def walk(i, j, parent):
            ch = board[i][j]
            node = parent.get(ch)
            if node is None:
                return
            word = node.pop(None, None)
            if word is not None:
                out.append(word)
            if node:
                board[i][j] = "#"
                if i:
                    walk(i - 1, j, node)
                if j:
                    walk(i, j - 1, node)
                if i + 1 < h:
                    walk(i + 1, j, node)
                if j + 1 < w:
                    walk(i, j + 1, node)
                board[i][j] = ch
            if not node:
                del parent[ch]

        for i in range(h):
            for j in range(w):
                if board[i][j] in root:
                    walk(i, j, root)
        return out
