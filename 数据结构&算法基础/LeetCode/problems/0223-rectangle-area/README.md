# 223. 矩形面积

[力扣中国站原题](https://leetcode.cn/problems/rectangle-area/) · 中等 · [主实现](solution.py) · [对照实现](alternative.py) · [同组题目](../../catalog/0201-0300.md)

本次实测优先选用[对照实现](alternative.py)。时间和内存两项均不低于另一版，至少一项更高。[本题判题记录](https://leetcode.cn/problems/rectangle-area/submissions/764145293/)已核对 3080/3080 个用例。运行时间 2 ms，击败 **49.61%**，内存 19 MB，击败 97.29%。 [查看同语言对比](../../官方判题.md)

求两个边平行于坐标轴的矩形的总覆盖面积。

## 投影求交后做容斥

先把两个矩形的面积相加，再算出横纵两个投影区间的交长，用它们的乘积扣除重叠部分。

## 为什么成立

任一点同时位于两个矩形内，等价于横纵坐标分别位于对应投影交集中。该区域在总和里恰好多计了一次。

## Python 3 实现

```python
class Solution:
    def computeArea(self, ax1, ay1, ax2, ay2, bx1, by1, bx2, by2):
        w = max(0, min(ax2, bx2) - max(ax1, bx1))
        h = max(0, min(ay2, by2) - max(ay1, by1))
        return (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - w * h
```

时间为 O(1)，辅助空间为 O(1)。

## 对照实现 · 先排除投影分离的矩形

先求两个面积之和，若任一方向投影没有正长度交集就直接返回。重叠时，用较小的上界减去较大的下界求出每个交叠长度。

只有交叠区域在面积和中被计算两次，扣除一次就得到并集。相切时交叠面积为零。

时间为 O(1)，辅助空间为 O(1)。一个矩形退化为线段时，即使投影判定没有提前返回，计算得到的重合宽度或高度也为零。

```python
class Solution:
    def computeArea(self, ax1, ay1, ax2, ay2, bx1, by1, bx2, by2):
        total = (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1)
        if ax2 <= bx1 or bx2 <= ax1 or ay2 <= by1 or by2 <= ay1:
            return total
        width = (ax2 if ax2 < bx2 else bx2) - (ax1 if ax1 > bx1 else bx1)
        height = (ay2 if ay2 < by2 else by2) - (ay1 if ay1 > by1 else by1)
        return total - width * height
```

## 边界与验证

投影不相交时交长取零。两个方向要分别截断，不能直接相乘再判断。

本地通过 2 组公开输入和 100 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

几何 · 数学

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
