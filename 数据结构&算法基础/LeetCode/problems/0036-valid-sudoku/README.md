# 36. 有效的数独

[力扣中国站原题](https://leetcode.cn/problems/valid-sudoku/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0001-0100.md)

[本题判题记录](https://leetcode.cn/problems/valid-sudoku/submissions/764033787/)已核对 507/507 个用例。运行时间 2 ms，击败 **83.07%**，内存 19 MB，击败 88.54%。 [查看同语言对比](../../官方判题.md)

判断已有数字是否满足数独的三类不重复约束。

## 用行、列和九宫格的掩码检查冲突

给每一行、每一列和每一个九宫格分配一个整数，每位表示某个数字是否已经出现。遇到数字时先合并相关的三张掩码检查，再同时登记。

## 为什么成立

第一个违反约束的单元格一定与某个已经访问的数字冲突。三张掩码恰好覆盖它所属的全部约束范围。

## Python 3 实现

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

时间为 固定棋盘 O(1)，最多 81 格，辅助空间为 O(1)。

## 边界与验证

空格不参加查重。检查当前数字的合法性不能推出整个棋盘一定能填满。

本地通过 2 组公开输入和 100 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

数组 · 哈希表 · 矩阵

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
