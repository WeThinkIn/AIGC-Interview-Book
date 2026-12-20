# 836. 矩形重叠

[力扣中国站原题](https://leetcode.cn/problems/rectangle-overlap/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0801-0900.md)

判定两个轴对齐矩形的重叠部分是否有正面积。

## 分别检查横纵轴上的正长度交集

每个方向都用较大的起始坐标和较小的终止坐标确定交集，要求两个方向的交集长度都大于零。

## 为什么成立

矩形交集是两个坐标区间交集的笛卡尔积，面积等于两段长度之积。两段都严格为正才能有正面积。

## Python 3 实现

```python
class Solution:
    def isRectangleOverlap(self, rec1, rec2):
        a, b, c, d = rec1
        x, y, u, v = rec2
        return max(a, x) < min(c, u) and max(b, y) < min(d, v)
```

时间为 O(1)，辅助空间为 O(1)。

## 边界与验证

共用一条边或仅接触一个顶点不算重叠。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

几何 · 数学

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
