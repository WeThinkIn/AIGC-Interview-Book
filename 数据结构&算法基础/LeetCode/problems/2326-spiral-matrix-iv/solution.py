class Solution:
    def spiralMatrix(self, m, n, head):
        out = [[-1] * n for _ in range(m)]
        i = j = dr = 0
        dc = 1
        while head:
            out[i][j] = head.val
            head = head.next
            x, y = i + dr, j + dc
            if not (0 <= x < m and 0 <= y < n and out[x][y] == -1):
                dr, dc = dc, -dr
            i += dr
            j += dc
        return out
