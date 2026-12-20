# 348. 设计井字棋

中等 · 算法 · [原题](https://leetcode.cn/problems/design-tic-tac-toe/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../347/README.md) · [下一题](../349/README.md)

在合法落子序列中，实时判断当前玩家是否占满某行、某列或主副对角线。

**会员题，仅完成本地验证。** 本题参考 [Doocs 公开题型说明](https://github.com/doocs/leetcode/blob/a53b868b7e9463b2e78f72ebf819c7c40c70c68b/solution/0300-0399/0348.Design%20Tic-Tac-Toe/README.md)（CC BY-SA 4.0）核对题意和接口。方法签名依据公开资料整理，仍需与会员编辑器的当前模板核对。源码及补充测试由本书另行实现。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](solution.py) | 会员题 · 仅本地 | — | — | — | — | — |
| [C++](solution.cpp) | 会员题 · 仅本地 | — | — | — | — | — |
| [Java](Solution.java) | 会员题 · 仅本地 | — | — | — | — | — |

</div>

## 按玩家符号维护行、列和两条对角线

给两位玩家分别记正一与负一，每次只更新经过当前格的直线计数，检查其绝对值是否等于棋盘边长。

### 为什么成立

一条线最多有 n 个格子。只有全部格子都被同一玩家占据，符号和的绝对值才可能达到 n。

时间复杂度为 `每次落子 O(1)`，辅助空间为 `O(n)`。

### 边界条件

中心格可能同时落在两条对角线上。题目保证不会重复落子且获胜后停止。

### Python 3

```python
class TicTacToe:
    def __init__(self, n):
        self.n = n
        self.rows = [0] * n
        self.cols = [0] * n
        self.main = self.other = 0

    def move(self, row, col, player):
        step = 1 if player == 1 else -1
        self.rows[row] += step
        self.cols[col] += step
        if row == col:
            self.main += step
        if row + col == self.n - 1:
            self.other += step
        if self.n in (
            abs(self.rows[row]),
            abs(self.cols[col]),
            abs(self.main),
            abs(self.other),
        ):
            return player
        return 0
```

## C++ 与 Java 的实现细节

两名玩家分别记作正一和负一，每步只更新对应行、列和所在对角线。若某条线的总和绝对值达到 n，这条线就全属于同一玩家。题目保证落子合法。单步 O(1)，空间 O(n)。

### C++

```cpp
class TicTacToe {
    int n, diag = 0, anti = 0;
    vector<int> rows, cols;

public:
    TicTacToe(int n) : n(n), rows(n), cols(n) {}
    int move(int row, int col, int player) {
        int x = player == 1 ? 1 : -1;
        rows[row] += x;
        cols[col] += x;
        if (row == col) diag += x;
        if (row + col == n - 1) anti += x;
        return abs(rows[row]) == n || abs(cols[col]) == n || abs(diag) == n || abs(anti) == n
                   ? player
                   : 0;
    }
};
```

### Java

```java
class TicTacToe {
    private final int n;
    private int diag, anti;
    private final int[] rows, cols;
    public TicTacToe(int n) {
        this.n = n;
        rows = new int[n];
        cols = new int[n];
    }
    public int move(int row, int col, int player) {
        int x = player == 1 ? 1 : -1;
        rows[row] += x;
        cols[col] += x;
        if (row == col) diag += x;
        if (row + col == n - 1) anti += x;
        return Math.abs(rows[row]) == n || Math.abs(cols[col]) == n || Math.abs(diag) == n
                || Math.abs(anti) == n
            ? player
            : 0;
    }
}
```

## 本地复核

Python 3 通过 13 项断言、C++ 通过 0 + 3 组、Java 通过 0 + 3 组。

会员题只用自拟用例，公开样例计为零。

[复现方法](../复现.md) · [本题证据](verification.json)
