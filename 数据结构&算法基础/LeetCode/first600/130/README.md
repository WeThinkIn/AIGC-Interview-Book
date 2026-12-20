# 130. 被围绕的区域

中等 · 算法 · [原题](https://leetcode.cn/problems/surrounded-regions/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../129/README.md) · [下一题](../131/README.md)

原地将被 X 包围的 O 区域填成 X，保留与边界相连的 O。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/surrounded-regions/submissions/764037715/) | 59/59 | 3 ms | 86.70% | 21.9 MB | 83.21% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 从边界反向标记连通区域

从四条边上的 O 出发，沿四邻格搜索，把到达的格子临时写成 #。最后只将标记格恢复为 O，其余全部置为 X。

### 为什么成立

一个区域能逃到边界，当且仅当从边界也能沿同一路径反向到达该区域。因此被标记的格子正好是需要保留的部分。

时间复杂度为 `O(mn)`，辅助空间为 `O(mn)`。

### 边界条件

入栈时就做标记。单行或单列时同一格可能在初始化阶段被多次检查。

### Python 3

```python
class Solution:
    def solve(self, board):
        m, n = len(board), len(board[0])
        stack = []

        def mark(i, j):
            if board[i][j] == "O":
                board[i][j] = "#"
                stack.append((i, j))

        for i in range(m):
            mark(i, 0)
            mark(i, n - 1)
        for j in range(n):
            mark(0, j)
            mark(m - 1, j)
        while stack:
            i, j = stack.pop()
            if i:
                mark(i - 1, j)
            if i + 1 < m:
                mark(i + 1, j)
            if j:
                mark(i, j - 1)
            if j + 1 < n:
                mark(i, j + 1)
        for row in board:
            for j, x in enumerate(row):
                row[j] = "O" if x == "#" else "X"
```

## C++ 与 Java 的实现细节

从边缘的 O 出发，把可达格先标记为安全。遍历结束后仅还原安全格，其余全部置为 X。时间 O(mn)，队列最坏空间 O(mn)。

### C++

```cpp
class Solution {
public:
    void solve(vector<vector<char>>& board) {
        int m = board.size(), n = board[0].size();
        vector<int> q;
        auto add = [&](int i, int j) {
            if (i >= 0 && i < m && j >= 0 && j < n && board[i][j] == 'O') {
                board[i][j] = '#';
                q.push_back(i * n + j);
            }
        };
        for (int i = 0; i < m; i++) {
            add(i, 0);
            add(i, n - 1);
        }
        for (int j = 0; j < n; j++) {
            add(0, j);
            add(m - 1, j);
        }
        for (int p = 0; p < q.size(); p++) {
            int i = q[p] / n, j = q[p] % n;
            add(i + 1, j);
            add(i - 1, j);
            add(i, j + 1);
            add(i, j - 1);
        }
        for (auto& row : board)
            for (char& c : row) c = c == '#' ? 'O' : 'X';
    }
};
```

### Java

```java
class Solution {
    public void solve(char[][] board) {
        int m = board.length, n = board[0].length;
        int[] q = new int[m * n], d = {0, 1, 0, -1, 0};
        int end = 0;
        for (int i = 0; i < m; i++)
            for (int j = 0; j < n; j++)
                if ((i == 0 || i == m - 1 || j == 0 || j == n - 1) && board[i][j] == 'O') {
                    board[i][j] = '#';
                    q[end++] = i * n + j;
                }
        for (int p = 0; p < end; p++)
            for (int k = 0; k < 4; k++) {
                int i = q[p] / n + d[k], j = q[p] % n + d[k + 1];
                if (i >= 0 && i < m && j >= 0 && j < n && board[i][j] == 'O') {
                    board[i][j] = '#';
                    q[end++] = i * n + j;
                }
            }
        for (char[] row : board)
            for (int j = 0; j < n; j++) row[j] = row[j] == '#' ? 'O' : 'X';
    }
}
```

## 本地复核

Python 3 通过 2 + 100 组、C++ 通过 2 + 9 组、Java 通过 2 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
