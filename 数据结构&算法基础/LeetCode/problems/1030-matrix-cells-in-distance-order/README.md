# 1030. 距离顺序排列矩阵单元格

[力扣中国站原题](https://leetcode.cn/problems/matrix-cells-in-distance-order/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1001-1100.md)

返回矩阵的所有格子，按到给定中心的曼哈顿距离从小到大排列。

## 按曼哈顿距离分桶

对每个坐标计算行差和列差的绝对值之和，以距离为下标存入桶，再按下标依次输出。

## 为什么成立

距离是范围在零和 m+n−2 之间的整数。每个格子恰进入一个桶，依次展开就得到非递减距离序列。

## Python 3 实现

```python
class Solution:
    def allCellsDistOrder(self, rows, cols, rCenter, cCenter):
        groups = [[] for _ in range(rows + cols - 1)]
        for i in range(rows):
            for j in range(cols):
                groups[abs(i - rCenter) + abs(j - cCenter)].append([i, j])
        return [p for g in groups for p in g]
```

时间为 O(mn)，辅助空间为 O(mn)。

## 边界与验证

同一桶内不要求固定顺序。单行、单列和中心在角落时仍在所设范围内。

本地通过 3 组公开输入和 72 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

几何 · 数组 · 数学 · 矩阵

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
