# 289. 生命游戏

中等 · 算法 · [原题](https://leetcode.cn/problems/game-of-life/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../288/README.md) · [下一题](../290/README.md)

按八邻格的存活数同步更新整个面板，原地写入下一代。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/game-of-life/submissions/764043631/) | 23/23 | 0 ms | 100.00% | 19.2 MB | 56.20% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 在每格的两个二进制位保存前后状态

第一遍只读最低位计算邻居数量，把下一代是否存活写到第二位。所有格子计算完毕后统一右移一位。

### 为什么成立

写第二位时保留了旧状态的最低位，每次统计看到的均是同一代。邻居为三时必存活，为二时保留原存活状态，其他情况死亡。

时间复杂度为 `O(mn)`，辅助空间为 `O(1)`。

### 边界条件

遍历三乘三邻域时要扣除自身，并把边界截断到合法范围。

### Python 3

```python
class Solution:
    def gameOfLife(self, board):
        m, n = len(board), len(board[0])
        for i, row in enumerate(board):
            for j in range(n):
                total = -(row[j] & 1)
                for x in range(max(i - 1, 0), min(i + 2, m)):
                    for y in range(max(j - 1, 0), min(j + 2, n)):
                        total += board[x][y] & 1
                if total == 3 or (total == 2 and row[j] & 1):
                    row[j] |= 2
        for row in board:
            for j in range(n):
                row[j] >>= 1
```

## C++ 与 Java 的实现细节

在同一个整数里用最低位保存旧状态，次低位暂存新状态。统计邻居时只读最低位，全盘计算后统一右移。时间 O(mn)，辅助空间 O(1)。

### C++

```cpp
class Solution {
public:
    void gameOfLife(vector<vector<int>>& board) {
        int m = board.size(), n = board[0].size();
        for (int i = 0; i < m; i++)
            for (int j = 0; j < n; j++) {
                int live = 0;
                for (int r = max(0, i - 1); r <= min(m - 1, i + 1); r++)
                    for (int c = max(0, j - 1); c <= min(n - 1, j + 1); c++)
                        if (r != i || c != j) live += board[r][c] & 1;
                if (live == 3 || (live == 2 && board[i][j] == 1)) board[i][j] |= 2;
            }
        for (int i = 0; i < m; i++)
            for (int j = 0; j < n; j++)
                board[i][j] >>= 1;
    }
};
```

### Java

```java
class Solution {
    public void gameOfLife(int[][] board) {
        int m = board.length, n = board[0].length;
        for (int i = 0; i < m; i++)
            for (int j = 0; j < n; j++) {
                int live = 0;
                for (int r = Math.max(0, i - 1); r <= Math.min(m - 1, i + 1); r++)
                    for (int c = Math.max(0, j - 1); c <= Math.min(n - 1, j + 1); c++)
                        if (r != i || c != j) live += board[r][c] & 1;
                if (live == 3 || (live == 2 && board[i][j] == 1)) board[i][j] |= 2;
            }
        for (int i = 0; i < m; i++)
            for (int j = 0; j < n; j++)
                board[i][j] >>= 1;
    }
}
```

## 本地复核

Python 3 通过 2 + 100 组、C++ 通过 2 + 9 组、Java 通过 2 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
