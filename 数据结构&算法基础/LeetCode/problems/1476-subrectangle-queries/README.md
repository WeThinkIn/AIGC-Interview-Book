# 1476. 子矩形查询

[力扣中国站原题](https://leetcode.cn/problems/subrectangle-queries/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1401-1500.md)

支持把整个子矩形改成同一个值，并查询任意格子的当前值。

## 记录矩形覆盖并按逆序查询

每次更新只记录矩形和新值。查询时从新到旧检查覆盖范围，命中一次即可返回。

## 为什么成立

同一格被多次更新时最后一次覆盖决定最终值。倒序查到的第一条命中记录正是最后一次更新，若没有则使用原值。

## Python 3 实现

```python
class SubrectangleQueries:
    def __init__(self, rectangle):
        self.base = rectangle
        self.changes = []

    def updateSubrectangle(self, row1, col1, row2, col2, newValue):
        self.changes.append((row1, col1, row2, col2, newValue))

    def getValue(self, row, col):
        for r, c, u, v, value in reversed(self.changes):
            if r <= row <= u and c <= col <= v:
                return value
        return self.base[row][col]
```

时间为 更新均摊 O(1)，查询最坏 O(u)，辅助空间为 O(u) 额外空间，另持有原矩阵引用。

## 边界与验证

行列坐标均包含两个端点。该写法适用于更新较多且记录数量受限的情况。

本地通过 2 组公开输入和 82 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

设计 · 数组 · 矩阵

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
