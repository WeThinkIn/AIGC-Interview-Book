# 1706. 球会落何处

[力扣中国站原题](https://leetcode.cn/problems/where-will-the-ball-fall/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1701-1800.md)

从网格顶端每一列各放一颗球，求其最终落点，被卡住的球记为负一。

## 自底向上合成各入口的落点

从底部开始，保存进入下一行每一列会到达的出口。对于本行某列，只有相邻列存在且挡板同向时才能滑到下行相邻列。

## 为什么成立

某列的运动一旦通过当前行，后续结果只取决于下一行的入口。由底层出口恒等映射向上合成所有行，就能得到顶端各球的最终结果。

## Python 3 实现

```python
class Solution:
    def findBall(self, grid):
        n = len(grid[0])
        dest = list(range(n))
        for row in reversed(grid):
            dest = [
                dest[i + x] if 0 <= i + x < n and row[i + x] == x else -1
                for i, x in enumerate(row)
            ]
        return dest
```

时间为 O(mn)，辅助空间为 O(n)。

## 边界与验证

两块挡板形成 V 形时会卡球。单列的任何挡板都会把球推向边界。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 矩阵 · 模拟

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
