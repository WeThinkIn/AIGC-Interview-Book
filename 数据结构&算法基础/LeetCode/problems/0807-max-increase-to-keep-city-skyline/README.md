# 807. 保持城市天际线

[力扣中国站原题](https://leetcode.cn/problems/max-increase-to-keep-city-skyline/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0801-0900.md)

不改变各行各列最高轮廓，求所有格子最多可以增加的高度总和。

## 以同行同列最大值的较小者封顶

先求每列最大值，再逐行计算本行最大值。每格允许达到的最高值是对应两个最大值中较小的一个。

## 为什么成立

任何超出这个上界的增高都会改变至少一个方向的轮廓。把每格都增到该上界也不改变行列原有最大值，因此各项的上界能同时达到。

## Python 3 实现

```python
class Solution:
    def maxIncreaseKeepingSkyline(self, grid):
        top = list(map(max, zip(*grid)))
        return sum(
            min(high, y) - x
            for row in grid
            for high in (max(row),)
            for x, y in zip(row, top)
        )
```

时间为 O(n²)，辅助空间为 O(n)。

## 边界与验证

原本就达到一侧最高值的格子无法继续增高。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

贪心 · 数组 · 矩阵

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
