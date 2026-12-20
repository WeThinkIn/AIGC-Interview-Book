# 1037. 有效的回旋镖

[力扣中国站原题](https://leetcode.cn/problems/valid-boomerang/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1001-1100.md)

判断三个点是否互不相同并且不在同一条直线上。

## 用二维叉积判定三点不共线

从第一个点出发得到两个向量，比较叉积展开式的两项是否相等。

## 为什么成立

叉积绝对值是三角形面积的两倍，只有面积非零时三点才互异且不共线。

## Python 3 实现

```python
class Solution:
    def isBoomerang(self, points):
        (x, y), (u, v), (p, q) = points
        return (u - x) * (q - y) != (v - y) * (p - x)
```

时间为 O(1)，辅助空间为 O(1)。

## 边界与验证

重合点对应零向量或相同向量，叉积自动为零。竖直线无需除法。

本地通过 2 组公开输入和 72 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

几何 · 数组 · 数学

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
