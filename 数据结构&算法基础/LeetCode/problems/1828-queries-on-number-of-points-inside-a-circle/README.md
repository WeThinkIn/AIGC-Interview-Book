# 1828. 统计一个圆中点的数目

[力扣中国站原题](https://leetcode.cn/problems/queries-on-number-of-points-inside-a-circle/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1801-1900.md)

给定平面上的点和一组圆，返回每个圆内及圆周上共有多少个点。

## 用平方距离判断点是否在圆内

为每个圆枚举所有点，计算横纵坐标差的平方和，和半径平方比较。

## 为什么成立

距离和半径均为非负数，平方不改变大小关系。平方和不超过半径平方就恰好表示点在闭圆盘中。

## Python 3 实现

```python
class Solution:
    def countPoints(self, points, queries):
        return [
            sum((x - u) ** 2 + (y - v) ** 2 <= r * r for x, y in points)
            for u, v, r in queries
        ]
```

时间为 O(nq)，辅助空间为 O(1)，不计输出。

## 边界与验证

落在圆周上的点也计入，重复坐标按出现次数计算。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

几何 · 数组 · 数学

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
