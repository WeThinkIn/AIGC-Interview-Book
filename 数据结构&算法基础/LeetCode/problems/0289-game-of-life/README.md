# 289. 生命游戏

[力扣中国站原题](https://leetcode.cn/problems/game-of-life/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0201-0300.md)

[本题判题记录](https://leetcode.cn/problems/game-of-life/submissions/764043631/)已核对 23/23 个用例。运行时间 0 ms，击败 **100.00%**，内存 19.2 MB，击败 56.20%。 [查看同语言对比](../../官方判题.md)

按八邻格的存活数同步更新整个面板，原地写入下一代。

## 在每格的两个二进制位保存前后状态

第一遍只读最低位计算邻居数量，把下一代是否存活写到第二位。所有格子计算完毕后统一右移一位。

## 为什么成立

写第二位时保留了旧状态的最低位，每次统计看到的均是同一代。邻居为三时必存活，为二时保留原存活状态，其他情况死亡。

## Python 3 实现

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

时间为 O(mn)，辅助空间为 O(1)。

## 边界与验证

遍历三乘三邻域时要扣除自身，并把边界截断到合法范围。

本地通过 2 组公开输入和 100 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

数组 · 矩阵 · 模拟

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
