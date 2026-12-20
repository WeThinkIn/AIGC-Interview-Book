# 51. N 皇后

Hot 100 · 第 62 题 · 回溯

困难 · 算法 · [原题](https://leetcode.cn/problems/n-queens/) · [Hot 100 目录](../README.md) · [验证记录](verification.json) · [上一题](../131/README.md) · [下一题](../35/README.md)

列出 n×n 棋盘上所有合法的 n 皇后布局。

**数据范围与要求**　棋盘边长 n 为 1 到 9。恰放 n 个皇后，任意两个不能同一行、同一列或在同一条斜线上。每种布局均须输出。

Python 3 本次推荐[对照解](variant.py)。与内存击败率最高的版本相比，时间击败率高 0.0081 个百分点，内存击败率低 0.07 个百分点。官网显示的内存均为 19.1 MB，此处按击败率区分。表中同为 99.96% 的时间击败率，展开后为基础解 99.9561%、对照解 99.9642%。若优先内存，可看[基础解](main.py)。

C++ 本次推荐[对照解](alternative.cpp)。与内存击败率最高的版本相比，时间击败率高 13.90 个百分点，内存击败率低 16.97 个百分点。若优先内存，可看[基础解](solution.cpp)。

Java 本次推荐[基础解](Solution.java)。时间击败率并列最高，按内存击败率选出。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3 · 基础解](main.py) | [官网通过](https://leetcode.cn/problems/n-queens/submissions/764029527/) | 9/9 | 2 ms | 99.96% | 19.1 MB | 99.82% |
| [Python 3 · 对照解](variant.py) | [官网通过](https://leetcode.cn/problems/n-queens/submissions/764232082/) | 9/9 | 1 ms | 99.96% | 19.1 MB | 99.75% |
| [C++ · 基础解](solution.cpp) | [官网通过](https://leetcode.cn/problems/n-queens/submissions/764169447/) | 9/9 | 1 ms | 86.10% | 9.9 MB | 98.14% |
| [C++ · 对照解](alternative.cpp) | [官网通过](https://leetcode.cn/problems/n-queens/submissions/764232115/) | 9/9 | 0 ms | 100.00% | 10.1 MB | 81.16% |
| [Java · 基础解](Solution.java) | [官网通过](https://leetcode.cn/problems/n-queens/submissions/764169500/) | 9/9 | 0 ms | 100.00% | 45.5 MB | 99.63% |
| [Java · 对照解](Alternative.java) | [官网通过](https://leetcode.cn/problems/n-queens/submissions/764232158/) | 9/9 | 0 ms | 100.00% | 45.5 MB | 99.52% |

</div>

## 用列和两类对角线的位集合筛选

一行只放一枚皇后，用列掩码和两组对角线掩码计算这一行可放的位置。反复取可用集合的最低位，进入下一行时把两类斜线威胁分别左移和右移。

### 手推一例

输入为 `n = 4`。

一种合法输出 `[[".Q..","...Q","Q...","..Q."],["..Q.","Q...","...Q",".Q.."]]`。

按从零开始的列号记录每行皇后，一种放法是 [1,3,0,2]。行号与列号的和互不相同，差也互不相同，所以没有对角冲突。左右镜像得到另一种放法 [2,0,3,1]。

### 为什么成立

进入某一行时，三个掩码恰好描述前面所有皇后能攻击的列。只选择补集中的位置就不会冲突，每个合法棋盘又唯一对应一串行选择。Z 为解数，复杂度按题目小规模位运算计算。

时间复杂度为 `O(n! + n²Z) 上界`，辅助空间为 `O(n²) 不含输出`。

### 边界条件

Python 的按位取反有无限符号扩展，必须与 n 位有效掩码相与。行字符串可以预先构造并在多个解之间共享。

### 如何选解法

位掩码同时表示当前行的禁用列和两组对角线，逐个取最低可用位就能跳过冲突位置。首行只搜左半边，再把完整解镜像到右半边。奇数阶的中央列映射到自己，该分支应完整枚举一次，避免同一解输出两次。

### Python 3 · 基础解

```python
class Solution:
    def solveNQueens(self, n):
        mask = (1 << n) - 1
        rows = ["." * i + "Q" + "." * (n - 1 - i) for i in range(n)]
        path, result = [], []

        def visit(columns, left_diag, right_diag):
            if columns == mask:
                result.append(path.copy())
                return
            available = mask & ~(columns | left_diag | right_diag)
            while available:
                bit = available & -available
                available ^= bit
                path.append(rows[bit.bit_length() - 1])
                visit(columns | bit, (left_diag | bit) << 1, (right_diag | bit) >> 1)
                path.pop()

        visit(0, 0, 0)
        return result
```

## Python 3 · 利用左右对称减少首行的分支

首行皇后在左半区的解，与右半区的解一一镜像对应。只搜索左半区，找到答案时同时输出镜像。奇数列时首行正中间的分支独立完整搜索，避免重复。位集合记录受攻击的列。若有 K 个解，时间上界 O(n!+Kn²)，不计输出的辅助空间 O(n²)。

### Python 3 · 对照解

```python
class Solution:
    def solveNQueens(self, n):
        full = (1 << n) - 1
        values = ["." * i + "Q" + "." * (n - 1 - i) for i in range(n)]
        result = []
        path = []

        def dfs(cols, left, right, reflect):
            if cols == full:
                result.append([values[i] for i in path])
                if reflect:
                    result.append([values[n - 1 - i] for i in path])
                return
            free = full & ~(cols | left | right)
            while free:
                bit = free & -free
                free ^= bit
                path.append(bit.bit_length() - 1)
                dfs(cols | bit, (left | bit) << 1, (right | bit) >> 1, reflect)
                path.pop()

        for col in range((n + 1) // 2):
            bit = 1 << col
            path.append(col)
            dfs(bit, bit << 1, bit >> 1, col < n // 2)
            path.pop()
        return result
```

## C++ 与 Java 的实现细节

用三个掩码标记列和两条对角线的禁用位置，依次取出最低可用位。每次推进一行时两条斜线反向移位。搜索节点数上界 O(n!)，另计输出，棋盘或候选行占 O(n²) 空间。

### C++ · 基础解

```cpp
class Solution {
public:
    vector<vector<string>> solveNQueens(int n) {
        vector<vector<string>> out;
        vector<string> board(n, string(n, '.'));
        unsigned full = (1u << n) - 1;
        auto dfs = [&](auto&& self, int row, unsigned col, unsigned a, unsigned b) -> void {
            if (row == n) {
                out.push_back(board);
                return;
            }
            for (unsigned open = full & ~(col | a | b); open; open &= open - 1) {
                unsigned bit = open & -open;
                int j = __builtin_ctz(bit);
                board[row][j] = 'Q';
                self(self, row + 1, col | bit, (a | bit) << 1, (b | bit) >> 1);
                board[row][j] = '.';
            }
        };
        dfs(dfs, 0, 0, 0, 0);
        return out;
    }
};
```

## C++ · 利用左右对称减少首行的分支

首行皇后在左半区的解，与右半区的解一一镜像对应。只搜索左半区，找到答案时同时输出镜像。奇数列时首行正中间的分支独立完整搜索，避免重复。位集合记录受攻击的列。若有 K 个解，时间上界 O(n!+Kn²)，不计输出的辅助空间 O(n²)。

### C++ · 对照解

```cpp
class Solution {
public:
    vector<vector<string>> solveNQueens(int n) {
        vector<vector<string>> result;
        vector<string> board(n, string(n, '.'));
        unsigned mask = (1u << n) - 1;
        auto dfs = [&](auto&& self, int r, unsigned cols, unsigned a, unsigned b,
                       bool mirror) -> void {
            if (r == n) {
                result.push_back(board);
                if (mirror) {
                    result.push_back(board);
                    for (auto& row : result.back())
                        reverse(row.begin(), row.end());
                }
                return;
            }
            for (unsigned free = mask & ~(cols | a | b); free; free &= free - 1) {
                unsigned bit = free & -free;
                int j = __builtin_ctz(bit);
                board[r][j] = 'Q';
                self(self, r + 1, cols | bit, (a | bit) << 1, (b | bit) >> 1, mirror);
                board[r][j] = '.';
            }
        };
        for (int j = 0; j < (n + 1) / 2; j++) {
            unsigned bit = 1u << j;
            board[0][j] = 'Q';
            dfs(dfs, 1, bit, bit << 1, bit >> 1, j < n / 2);
            board[0][j] = '.';
        }
        return result;
    }
};
```

## Java 实现

### Java · 基础解

```java
class Solution {
    private void place(int full, int col, int a, int b, int row, String[] lines, String[] board,
        List<List<String>> out) {
        if (col == full) {
            out.add(Arrays.asList(board.clone()));
            return;
        }
        for (int open = full & ~(col | a | b); open != 0; open &= open - 1) {
            int bit = open & -open;
            board[row] = lines[Integer.numberOfTrailingZeros(bit)];
            place(full, col | bit, (a | bit) << 1, (b | bit) >>> 1, row + 1, lines, board, out);
        }
    }

    public List<List<String>> solveNQueens(int n) {
        String[] lines = new String[n];
        char[] s = new char[n];
        Arrays.fill(s, '.');
        for (int i = 0; i < n; i++) {
            s[i] = 'Q';
            lines[i] = new String(s);
            s[i] = '.';
        }
        List<List<String>> out = new ArrayList<>();
        place((1 << n) - 1, 0, 0, 0, 0, lines, new String[n], out);
        return out;
    }
}
```

## Java · 利用左右对称减少首行的分支

首行皇后在左半区的解，与右半区的解一一镜像对应。只搜索左半区，找到答案时同时输出镜像。奇数列时首行正中间的分支独立完整搜索，避免重复。位集合记录受攻击的列。若有 K 个解，时间上界 O(n!+Kn²)，不计输出的辅助空间 O(n²)。

### Java · 对照解

```java
class Solution {
    private void dfs(
        int r, int taken, int l, int u, int[] cols, String[] lines, List<List<String>> out) {
        int n = cols.length;
        if (r == n) {
            List<String> board = new ArrayList<>(n);
            for (int j : cols)
                board.add(lines[j]);
            out.add(board);
            if (cols[0] < n / 2) {
                List<String> other = new ArrayList<>(n);
                for (int j : cols)
                    other.add(lines[n - 1 - j]);
                out.add(other);
            }
            return;
        }
        for (int free = ((1 << n) - 1) & ~(taken | l | u); free != 0; free &= free - 1) {
            int bit = free & -free;
            cols[r] = Integer.numberOfTrailingZeros(bit);
            dfs(r + 1, taken | bit, (l | bit) << 1, (u | bit) >>> 1, cols, lines, out);
        }
    }
    public List<List<String>> solveNQueens(int n) {
        List<List<String>> out = new ArrayList<>();
        String[] lines = new String[n];
        char[] row = new char[n];
        Arrays.fill(row, '.');
        for (int j = 0; j < n; ++j) {
            row[j] = 'Q';
            lines[j] = new String(row);
            row[j] = '.';
        }
        int[] cols = new int[n];
        for (int j = 0; j < (n + 1) / 2; j++) {
            int bit = 1 << j;
            cols[0] = j;
            dfs(1, bit, bit << 1, bit >>> 1, cols, lines, out);
        }
        return out;
    }
}
```

## 本地复核

Python 3 · 基础解 通过 2 + 9 组、Python 3 · 对照解 通过 2 + 9 组、C++ · 基础解 通过 2 + 7 组、C++ · 对照解 通过 2 + 7 组、Java · 基础解 通过 2 + 7 组、Java · 对照解 通过 2 + 7 组。

另用[手推例子](../examples.json)和边界输入逐版复核，这些检查单独统计。

本题另有 9 组输入用于[专项测试](../check_domains.py)。在 Hot 100 目录运行 `python3 -B check_domains.py --only 51` 可复测本题所有版本。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
