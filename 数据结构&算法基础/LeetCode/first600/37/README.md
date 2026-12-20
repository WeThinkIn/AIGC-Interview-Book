# 37. 解数独

困难 · 算法 · [原题](https://leetcode.cn/problems/sudoku-solver/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../36/README.md) · [下一题](../38/README.md)

把保证有唯一解的九宫格数独原地填完。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/sudoku-solver/submissions/764033837/) | 10/10 | 40 ms | 99.51% | 19.3 MB | 57.91% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 优先填写候选数字最少的格子

用三个掩码计算空位能填哪些数。在未填的 E 个位置中优先选分支最少的格子，逐一尝试可用位。每次回退要同时恢复行、列和九宫格掩码。

### 为什么成立

候选掩码排除的每一位都违反已填写的约束。搜索会尝试剩余的所有可能，改变变量选择顺序不会删去合法答案。找到完整填写后直接返回，保留棋盘结果。

时间复杂度为 `O(E·T)，T 为实际搜索节点数`，辅助空间为 `O(E + 1)`。

### 边界条件

Python 按位取反会保留高位，须再限制为九位。零候选表示这一条路径已经失败，不能继续向下填。最坏搜索量随空格数呈指数增长。

### Python 3

```python
class Solution:
    def solveSudoku(self, board: list[list[str]]) -> None:
        full = (1 << 9) - 1
        rows, cols, boxes = [0] * 9, [0] * 9, [0] * 9
        empty = []
        for r, line in enumerate(board):
            for c, ch in enumerate(line):
                b = r // 3 * 3 + c // 3
                if ch == ".":
                    empty.append((r, c, b))
                else:
                    mask = 1 << (ord(ch) - 49)
                    rows[r] |= mask
                    cols[c] |= mask
                    boxes[b] |= mask

        def search(start):
            if start == len(empty):
                return True
            best, fewest = start, 10
            for i in range(start, len(empty)):
                r, c, b = empty[i]
                choices = full & ~(rows[r] | cols[c] | boxes[b])
                count = choices.bit_count()
                if count < fewest:
                    best, fewest = i, count
                    if count < 2:
                        break
            if fewest == 0:
                return False
            empty[start], empty[best] = empty[best], empty[start]
            r, c, b = empty[start]
            choices = full & ~(rows[r] | cols[c] | boxes[b])
            while choices:
                bit = choices & -choices
                choices ^= bit
                rows[r] |= bit
                cols[c] |= bit
                boxes[b] |= bit
                board[r][c] = str(bit.bit_length())
                if search(start + 1):
                    return True
                rows[r] ^= bit
                cols[c] ^= bit
                boxes[b] ^= bit
            board[r][c] = "."
            empty[start], empty[best] = empty[best], empty[start]
            return False

        search(0)
```

## C++ 与 Java 的实现细节

每次挑选候选数字最少的空格，利用行列宫掩码逐位枚举。把当前空格换到未填区末端，递归失败时只撤销相关位。E 个空格的粗略上界 O(E·9ᴱ)，栈深 O(E)。

### C++

```cpp
class Solution {
    int row[9], col[9], box[9], empty[81];
    bool fillCell(vector<vector<char>>& board, int left) {
        if (left == 0) return true;
        int pick = 0, best = 10;
        for (int k = 0; k < left; k++) {
            int p = empty[k], i = p / 9, j = p % 9, b = i / 3 * 3 + j / 3;
            int choices = __builtin_popcount(511 & ~(row[i] | col[j] | box[b]));
            if (choices < best) {
                pick = k;
                best = choices;
                if (best <= 1) break;
            }
        }
        int p = empty[pick], i = p / 9, j = p % 9, b = i / 3 * 3 + j / 3;
        empty[pick] = empty[left - 1];
        empty[left - 1] = p;
        for (int bits = 511 & ~(row[i] | col[j] | box[b]); bits != 0; bits &= bits - 1) {
            int x = bits & -bits;
            board[i][j] = (char)('1' + __builtin_ctz(x));
            row[i] |= x;
            col[j] |= x;
            box[b] |= x;
            if (fillCell(board, left - 1)) return true;
            row[i] ^= x;
            col[j] ^= x;
            box[b] ^= x;
        }
        board[i][j] = '.';
        return false;
    }

public:
    void solveSudoku(vector<vector<char>>& board) {
        int left = 0;
        for (int i = 0; i < 9; i++) row[i] = col[i] = box[i] = 0;
        for (int i = 0; i < 9; i++)
            for (int j = 0; j < 9; j++) {
                if (board[i][j] == '.')
                    empty[left++] = 9 * i + j;
                else {
                    int x = 1 << (board[i][j] - '1');
                    row[i] |= x;
                    col[j] |= x;
                    box[i / 3 * 3 + j / 3] |= x;
                }
            }
        fillCell(board, left);
    }
};
```

### Java

```java
class Solution {
    private final int[] row = new int[9], col = new int[9], box = new int[9],
                        empty = new int[81];
    boolean fillCell(char[][] board, int left) {
        if (left == 0)
            return true;
        int pick = 0, best = 10;
        for (int k = 0; k < left; k++) {
            int p = empty[k], i = p / 9, j = p % 9, b = i / 3 * 3 + j / 3;
            int choices = Integer.bitCount(511 & ~(row[i] | col[j] | box[b]));
            if (choices < best) {
                pick = k;
                best = choices;
                if (best <= 1)
                    break;
            }
        }
        int p = empty[pick], i = p / 9, j = p % 9, b = i / 3 * 3 + j / 3;
        empty[pick] = empty[left - 1];
        empty[left - 1] = p;
        for (int bits = 511 & ~(row[i] | col[j] | box[b]); bits != 0; bits &= bits - 1) {
            int x = bits & -bits;
            board[i][j] = (char) ('1' + Integer.numberOfTrailingZeros(x));
            row[i] |= x;
            col[j] |= x;
            box[b] |= x;
            if (fillCell(board, left - 1))
                return true;
            row[i] ^= x;
            col[j] ^= x;
            box[b] ^= x;
        }
        board[i][j] = '.';
        return false;
    }

    public void solveSudoku(char[][] board) {
        int left = 0;
        for (int i = 0; i < 9; i++) row[i] = col[i] = box[i] = 0;
        for (int i = 0; i < 9; i++)
            for (int j = 0; j < 9; j++) {
                if (board[i][j] == '.')
                    empty[left++] = 9 * i + j;
                else {
                    int x = 1 << (board[i][j] - '1');
                    row[i] |= x;
                    col[j] |= x;
                    box[i / 3 * 3 + j / 3] |= x;
                }
            }
        fillCell(board, left);
    }
}
```

## 本地复核

Python 3 通过 1 + 32 组、C++ 通过 1 + 9 组、Java 通过 1 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
