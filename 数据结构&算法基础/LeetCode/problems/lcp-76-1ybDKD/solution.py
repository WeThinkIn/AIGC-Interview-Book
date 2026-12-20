class Solution:
    def getSchemeCount(self, n, m, chessboard):
        if n < m:
            chessboard = list(zip(*chessboard))
            n, m = m, n
        # 状态依次为 空、B、R、BB、BR、RB、RR。
        next_state = ((1, 3, 5, 3, 5, -1, -1), (2, 4, 6, -1, -1, 4, 6))
        dp = {0: 1}
        row_shift = 3 * m
        col_mask = (1 << row_shift) - 1
        for row in chessboard:
            for j, ch in enumerate(row):
                shift = 3 * j
                reset = col_mask ^ (7 << shift)
                nxt = {}
                colors = (
                    (0, 1)
                    if ch == "?"
                    else (0,)
                    if ch == "B"
                    else (1,)
                    if ch == "R"
                    else ()
                )
                for state, ways in dp.items():
                    col = state >> shift & 7
                    cur = state >> row_shift
                    if ch in ".?":
                        updated = state & col_mask if j == m - 1 else state
                        nxt[updated] = nxt.get(updated, 0) + ways
                    for color in colors:
                        trans = next_state[color]
                        x, y = trans[cur], trans[col]
                        if min(x, y) < 0:
                            continue
                        updated = (state & reset) | y << shift
                        if j + 1 < m:
                            updated |= x << row_shift
                        nxt[updated] = nxt.get(updated, 0) + ways
                dp = nxt
        return sum(dp.values())
