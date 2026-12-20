# 892. 三维形体的表面积

[力扣中国站原题](https://leetcode.cn/problems/surface-area-of-3d-shapes/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0801-0900.md)

给定每个格上堆放的立方体数量，求组合形体的总表面积。

## 先加单柱表面，再扣成对的接触面

每个非空柱有上下两个面和四个高度等于柱高的侧面。只和前一行、前一列的邻柱计算接触高度，扣除双方各自被遮住的部分。

## 为什么成立

相邻两柱贴合的面积为较小柱高。每一对只被下面或右边的柱处理一次，扣除两倍接触面积后恰好留下所有对外表面。

## Python 3 实现

```python
class Solution:
    def surfaceArea(self, grid):
        area = 0
        for i, row in enumerate(grid):
            for j, h in enumerate(row):
                if not h:
                    continue
                area += 4 * h + 2
                if i:
                    area -= 2 * min(h, grid[i - 1][j])
                if j:
                    area -= 2 * min(h, row[j - 1])
        return area
```

时间为 O(n²)，辅助空间为 O(1)。

## 边界与验证

高度为零时不能计算上下表面，底面和顶面都要计入。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

几何 · 数组 · 数学 · 矩阵

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
