# 36. 有效的数独

中等 · 算法 · [原题](https://leetcode.cn/problems/valid-sudoku/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../35/README.md) · [下一题](../37/README.md)

判断已有数字是否满足数独的三类不重复约束。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/valid-sudoku/submissions/764033787/) | 507/507 | 2 ms | 83.07% | 19 MB | 88.54% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 用行、列和九宫格的掩码检查冲突

给每一行、每一列和每一个九宫格分配一个整数，每位表示某个数字是否已经出现。遇到数字时先合并相关的三张掩码检查，再同时登记。

### 为什么成立

第一个违反约束的单元格一定与某个已经访问的数字冲突。三张掩码恰好覆盖它所属的全部约束范围。

时间复杂度为 `固定棋盘 O(1)，最多 81 格`，辅助空间为 `O(1)`。

### 边界条件

空格不参加查重。检查当前数字的合法性不能推出整个棋盘一定能填满。

### Python 3

```python
class Solution:
    def isValidSudoku(self, board: list[list[str]]) -> bool:
        rows, cols, boxes = [0] * 9, [0] * 9, [0] * 9
        for r, line in enumerate(board):
            for c, digit in enumerate(line):
                if digit == ".":
                    continue
                bit = 1 << (ord(digit) - 49)
                box = r // 3 * 3 + c // 3
                if bit & (rows[r] | cols[c] | boxes[box]):
                    return False
                rows[r] |= bit
                cols[c] |= bit
                boxes[box] |= bit
        return True
```

## C++ 与 Java 的实现细节

分别用九位掩码记录每行、每列和每个小宫已出现的数字。填入前对三个掩码取并集，再测试当前位。固定九宫格下时间和空间均为常数。

### C++

```cpp
class Solution {
public:
    bool isValidSudoku(vector<vector<char>>& board) {
        int row[9] = {}, col[9] = {}, box[9] = {};
        for (int i = 0; i < 9; i++)
            for (int j = 0; j < 9; j++) {
                if (board[i][j] == '.') continue;
                int k = i / 3 * 3 + j / 3, bit = 1 << (board[i][j] - '1');
                if (((row[i] | col[j] | box[k]) & bit) != 0) return false;
                row[i] |= bit;
                col[j] |= bit;
                box[k] |= bit;
            }
        return true;
    }
};
```

### Java

```java
class Solution {
    public boolean isValidSudoku(char[][] board) {
        int[] row = new int[9], col = new int[9], box = new int[9];
        for (int i = 0; i < 9; i++)
            for (int j = 0; j < 9; j++) {
                if (board[i][j] == '.')
                    continue;
                int k = i / 3 * 3 + j / 3, bit = 1 << (board[i][j] - '1');
                if (((row[i] | col[j] | box[k]) & bit) != 0)
                    return false;
                row[i] |= bit;
                col[j] |= bit;
                box[k] |= bit;
            }
        return true;
    }
}
```

## 本地复核

Python 3 通过 2 + 100 组、C++ 通过 2 + 9 组、Java 通过 2 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
