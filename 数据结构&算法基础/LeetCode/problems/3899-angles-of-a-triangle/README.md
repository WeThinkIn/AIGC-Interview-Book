# 3899. 三角形的内角度数

[力扣中国站原题](https://leetcode.cn/problems/angles-of-a-triangle/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/3801-3900.md)

给出三条正整数边长，若能组成非退化三角形，返回从小到大的三个内角度数。

## 先验证三角形不等式，再用余弦定理求角

对边长排序，检查较小两边之和是否严格大于最大边。以每条边为对边使用余弦定理求对应角，再把弧度转成度。

## 为什么成立

三角形中边越长，对角越大。按边长升序输出各自对应的内角，自然满足非递减要求。

## Python 3 实现

```python
from math import acos, degrees


class Solution:
    def internalAngles(self, sides):
        a, b, c = sorted(sides)
        if a + b <= c:
            return []

        def angle(p, q, r):
            return degrees(
                acos(max(-1.0, min(1.0, (q * q + r * r - p * p) / (2 * q * r))))
            )

        return [angle(a, b, c), angle(b, a, c), angle(c, a, b)]
```

时间为 O(1)，辅助空间为 O(1)。

## 边界与验证

两边和恰好等于第三边时面积为零，应返回空数组。对反余弦参数截断，避免浮点误差使其越界。

本地通过 2 组公开输入和 85 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

几何 · 数组 · 数学

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
