# 419. 棋盘上的战舰

中等 · 算法 · [原题](https://leetcode.cn/problems/battleships-in-a-board/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../418/README.md) · [下一题](../420/README.md)

棋盘上的标记组成互不正交相邻的水平或竖直连续段，求段数。

Python 3 推荐先看[对照解](alternative.py)。时间和内存两项均不低于另一版，至少一项更高。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [基础解](main.py) | [官网通过](https://leetcode.cn/problems/battleships-in-a-board/submissions/764048720/) | 27/27 | 2 ms | 54.37% | 20.6 MB | 94.17% |
| [对照解](alternative.py) | [官网通过](https://leetcode.cn/problems/battleships-in-a-board/submissions/764159910/) | 27/27 | 0 ms | 100.00% | 20.6 MB | 94.23% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 只计数每段的左端或上端

扫描标记格，只在其上方和左方都没有同类标记时增加计数。

### 为什么成立

横向段只有最左格没有左邻标记，纵向段只有最上格没有上邻标记。不同段不会上下左右相接，因此每段恰有一个格子入选。

时间复杂度为 `O(mn)`，辅助空间为 `O(1)`。

### 边界条件

首行和首列缺失的邻居当作空位。对角相邻不影响计数，扫描不改写棋盘。

### Python 3 · 基础解

```python
class Solution:
    def countBattleships(self, board):
        return sum(
            cell == "X"
            and (i == 0 or board[i - 1][j] == ".")
            and (j == 0 or row[j - 1] == ".")
            for i, row in enumerate(board)
            for j, cell in enumerate(row)
        )
```

## 保存左侧状态和上一行，直接识别舰首

逐行扫描时维护左边一个格子的值，并用上一行的引用查看正上方。当前有船且这两处都没有船时增加一次。

合法战舰为横向或纵向连续段，不同战舰不会上下左右相接。每一艘恰有一个格子的左侧与上方都为空。

时间为 O(mn)，辅助空间为 O(1)。新的一行须重置左侧状态，第一行不查上方。整个扫描不修改棋盘。

### Python 3 · 对照解

```python
class Solution:
    def countBattleships(self, board):
        ans = 0
        prev = None
        for row in board:
            last = "."
            for j, c in enumerate(row):
                if c == "X" and last == "." and (prev is None or prev[j] == "."):
                    ans += 1
                last = c
            prev = row
        return ans
```

## C++ 与 Java 的实现细节

每艘战舰都是一条直线且不与其他战舰正交接触，只有最左或最上的格子同时没有上方和左方邻居。逐格计数，时间 O(mn)，空间 O(1)，不修改棋盘。

### C++

```cpp
class Solution {
public:
    int countBattleships(vector<vector<char>>& board) {
        int ans = 0;
        for (int i = 0; i < board.size(); i++)
            for (int j = 0; j < board[0].size(); j++)
                if (board[i][j] == 'X' && (i == 0 || board[i - 1][j] != 'X') &&
                    (j == 0 || board[i][j - 1] != 'X'))
                    ans++;
        return ans;
    }
};
```

### Java

```java
class Solution {
    public int countBattleships(char[][] board) {
        int ans = 0;
        for (int i = 0; i < board.length; i++)
            for (int j = 0; j < board[0].length; j++)
                if (board[i][j] == 'X' && (i == 0 || board[i - 1][j] != 'X')
                    && (j == 0 || board[i][j - 1] != 'X'))
                    ans++;
        return ans;
    }
}
```

## 本地复核

基础解 通过 2 + 65 组、对照解 通过 2 + 65 组、C++ 通过 2 + 9 组、Java 通过 2 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
