# 529. 扫雷游戏

中等 · 算法 · [原题](https://leetcode.cn/problems/minesweeper/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../528/README.md) · [下一题](../530/README.md)

按扫雷游戏的揭示规则更新一次点击后的棋盘。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/minesweeper/submissions/764053926/) | 54/54 | 2 ms | 100.00% | 19.6 MB | 79.65% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 在棋盘上标记已入栈的格子

遇到 M 只更新被点击的格子。其余情况暂时把入栈空格写作 B，检查相邻格后，有数字就写数字，否则继续展开周围尚未揭示的空格。

### 为什么成立

临时标记不改变 M 的位置，因此不会影响相邻计数。只有零邻居计数的空格向外扩展，栈恰好覆盖需揭示的空白区域及其数字边界。

时间复杂度为 `O(mn)`，辅助空间为 `O(mn)`。

### 边界条件

行列范围分别裁剪到棋盘内。入栈时就标记能避免同一格被多个邻居重复加入。

### Python 3

```python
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
```

## C++ 与 Java 的实现细节

踩雷时直接标记结束。其余格子先入队再检查八邻域，有雷就写数量，无雷才继续展开。入队时标记防止重复访问。时间、空间上界均为 O(mn)，直接修改棋盘。

### C++

```cpp
class Solution {
public:
    vector<vector<char>> updateBoard(vector<vector<char>>& board, vector<int>& click) {
        int m = board.size(), n = board[0].size(), r = click[0], c = click[1];
        if (board[r][c] == 'M') {
            board[r][c] = 'X';
            return board;
        }
        vector<int> q(m * n);
        int head = 0, tail = 0;
        q[tail++] = r * n + c;
        board[r][c] = 'B';
        while (head < tail) {
            int val = q[head++], count = 0;
            r = val / n;
            c = val % n;
            int u = max(0, r - 1), v = min(m - 1, r + 1), l = max(0, c - 1), h = min(n - 1, c + 1);
            for (int i = u; i <= v; i++)
                for (int j = l; j <= h; j++)
                    if (board[i][j] == 'M') count++;
            if (count != 0) {
                board[r][c] = (char)('0' + count);
                continue;
            }
            for (int i = u; i <= v; i++)
                for (int j = l; j <= h; j++)
                    if (board[i][j] == 'E') {
                        board[i][j] = 'B';
                        q[tail++] = i * n + j;
                    }
        }
        return board;
    }
};
```

### Java

```java
class Solution {
    public char[][] updateBoard(char[][] board, int[] click) {
        int m = board.length, n = board[0].length, r = click[0], c = click[1];
        if (board[r][c] == 'M') {
            board[r][c] = 'X';
            return board;
        }
        int[] q = new int[m * n];
        int head = 0, tail = 0;
        q[tail++] = r * n + c;
        board[r][c] = 'B';
        while (head < tail) {
            int val = q[head++], count = 0;
            r = val / n;
            c = val % n;
            int u = Math.max(0, r - 1), v = Math.min(m - 1, r + 1), l = Math.max(0, c - 1),
                h = Math.min(n - 1, c + 1);
            for (int i = u; i <= v; i++)
                for (int j = l; j <= h; j++)
                    if (board[i][j] == 'M') count++;
            if (count != 0) {
                board[r][c] = (char) ('0' + count);
                continue;
            }
            for (int i = u; i <= v; i++)
                for (int j = l; j <= h; j++)
                    if (board[i][j] == 'E') {
                        board[i][j] = 'B';
                        q[tail++] = i * n + j;
                    }
        }
        return board;
    }
}
```

## 本地复核

Python 3 通过 2 + 50 组、C++ 通过 2 + 9 组、Java 通过 2 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
