class Solution:
    def updateBoard(self, board, click):
        x, y = click
        if board[x][y] == "M":
            board[x][y] = "X"
            return board
        m, n = len(board), len(board[0])
        todo = [(x, y)]
        board[x][y] = "B"
        while todo:
            i, j = todo.pop()
            count = 0
            around = []
            for u in range(max(0, i - 1), min(m, i + 2)):
                for v in range(max(0, j - 1), min(n, j + 2)):
                    if board[u][v] == "M":
                        count += 1
                    elif board[u][v] == "E":
                        around.append((u, v))
            if count:
                board[i][j] = str(count)
            else:
                for u, v in around:
                    board[u][v] = "B"
                    todo.append((u, v))
        return board
