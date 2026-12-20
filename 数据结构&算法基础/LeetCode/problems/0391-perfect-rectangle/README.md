# 391. 完美矩形

[力扣中国站原题](https://leetcode.cn/problems/perfect-rectangle/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0301-0400.md)

[本题判题记录](https://leetcode.cn/problems/perfect-rectangle/submissions/764047269/)已核对 52/52 个用例。运行时间 29 ms，击败 **76.67%**，内存 24.7 MB，击败 58.89%。 [查看同语言对比](../../官方判题.md)

判断所有小矩形是否无重叠且无缺口地覆盖一个大矩形。

## 用角点奇偶与面积同时验证

累计小矩形面积并维护外接矩形。对每个角点做一次集合翻转，使最终只留下出现奇数次的角。

## 为什么成立

在所有横纵边界组成的小格上，覆盖次数的奇偶性等于左下方向角点翻转的二维前缀异或。若仅余外框四角，每个内部小格都被覆盖奇数次，至少一次。总面积再与外框相等就排除了多覆盖。

## Python 3 实现

```python
class Solution:
    def isRectangleCover(self, rectangles):
        area = 0
        corners = set()
        left = bottom = float("inf")
        right = top = float("-inf")
        for x, y, u, v in rectangles:
            left = min(left, x)
            bottom = min(bottom, y)
            right = max(right, u)
            top = max(top, v)
            area += (u - x) * (v - y)
            corners.symmetric_difference_update(((x, y), (x, v), (u, y), (u, v)))
        return area == (right - left) * (top - bottom) and corners == {
            (left, bottom),
            (left, top),
            (right, bottom),
            (right, top),
        }
```

时间为 期望 O(n)，辅助空间为 O(n)。

## 边界与验证

仅比较面积无法排除重叠面积与空洞面积相互抵消。仅核对角点也可能漏掉额外的成对覆盖。

本地通过 3 组公开输入和 75 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

几何 · 数组 · 哈希表 · 数学

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
