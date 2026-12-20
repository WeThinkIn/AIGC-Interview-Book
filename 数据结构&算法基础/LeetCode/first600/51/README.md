# 51. N 皇后

困难 · 算法 · [原题](https://leetcode.cn/problems/n-queens/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../50/README.md) · [下一题](../52/README.md)

在 n×n 棋盘上放 n 个皇后，要求互不同列、同行或对角线，列出全部棋盘。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/n-queens/submissions/764029527/) | 9/9 | 2 ms | 99.96% | 19.1 MB | 99.82% |
| [C++](solution.cpp) | [官网通过](https://leetcode.cn/problems/n-queens/submissions/764169447/) | 9/9 | 1 ms | 86.10% | 9.9 MB | 98.14% |
| [Java](Solution.java) | [官网通过](https://leetcode.cn/problems/n-queens/submissions/764169500/) | 9/9 | 0 ms | 100.00% | 45.5 MB | 99.63% |

</div>

## 用列和两类对角线的位集合筛选

一行只放一枚皇后，用列掩码和两组对角线掩码计算这一行可放的位置。反复取可用集合的最低位，进入下一行时把两类斜线威胁分别左移和右移。

### 为什么成立

进入某一行时，三个掩码恰好描述前面所有皇后能攻击的列。只选择补集中的位置就不会冲突，每个合法棋盘又唯一对应一串行选择。Z 为解数，复杂度按题目小规模位运算计算。

时间复杂度为 `O(n! + n²Z) 上界`，辅助空间为 `O(n²) 不含输出`。

### 边界条件

Python 的按位取反有无限符号扩展，必须与 n 位有效掩码相与。行字符串可以预先构造并在多个解之间共享。

### Python 3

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

## C++ 与 Java 的实现细节

用三个掩码标记列和两条对角线的禁用位置，依次取出最低可用位。每次推进一行时两条斜线反向移位。搜索节点数上界 O(n!)，另计输出，棋盘或候选行占 O(n²) 空间。

### C++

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

### Java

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

## 本地复核

Python 3 通过 2 + 9 组、C++ 通过 2 + 7 组、Java 通过 2 + 7 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
