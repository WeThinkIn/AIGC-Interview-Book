# 2482. 行和列中一和零的差值

[力扣中国站原题](https://leetcode.cn/problems/difference-between-ones-and-zeros-in-row-and-column/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2401-2500.md)

对每个位置计算所在行和列中一的总数减去零的总数。

## 把一零差拆成行贡献和列贡献

先按列求一的数量乘二再减列高，得到每列的一零差。逐行同样得到行差，为该行每个位置加上对应列差。

## 为什么成立

一条长度固定的行或列中，零的个数等于总长度减一的个数。因此一减零就是二倍的一数减总长度。行列两项相加与原式相同。

## Python 3 实现

```python
class Solution:
    def onesMinusZeros(self, grid):
        m, n = len(grid), len(grid[0])
        cols = [2 * sum(col) - m for col in zip(*grid)]
        out = []
        for row in grid:
            d = 2 * sum(row) - n
            out.append([d + x for x in cols])
        return out
```

时间为 O(mn)，辅助空间为 O(n)，不计输出。

## 边界与验证

交点在行和列里各参与一次，本来就应算两次。矩阵可以是非正方形。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 矩阵 · 模拟

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
