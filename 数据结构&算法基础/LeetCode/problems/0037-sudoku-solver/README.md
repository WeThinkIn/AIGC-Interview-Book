# 37. 解数独

[力扣中国站原题](https://leetcode.cn/problems/sudoku-solver/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0001-0100.md)

[本题判题记录](https://leetcode.cn/problems/sudoku-solver/submissions/764033837/)已核对 10/10 个用例。运行时间 40 ms，击败 **99.51%**，内存 19.3 MB，击败 57.91%。 [查看同语言对比](../../官方判题.md)

把保证有唯一解的九宫格数独原地填完。

## 优先填写候选数字最少的格子

用三个掩码计算空位能填哪些数。在未填的 E 个位置中优先选分支最少的格子，逐一尝试可用位。每次回退要同时恢复行、列和九宫格掩码。

## 为什么成立

候选掩码排除的每一位都违反已填写的约束。搜索会尝试剩余的所有可能，改变变量选择顺序不会删去合法答案。找到完整填写后直接返回，保留棋盘结果。

## Python 3 实现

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

时间为 O(E·T)，T 为实际搜索节点数，辅助空间为 O(E + 1)。

## 边界与验证

Python 按位取反会保留高位，须再限制为九位。零候选表示这一条路径已经失败，不能继续向下填。最坏搜索量随空格数呈指数增长。

本地通过 1 组公开输入和 32 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

数组 · 哈希表 · 回溯 · 矩阵

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
