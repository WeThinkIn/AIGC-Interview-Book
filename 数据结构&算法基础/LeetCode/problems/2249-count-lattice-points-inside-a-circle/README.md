# 2249. 统计圆内格点数目

[力扣中国站原题](https://leetcode.cn/problems/count-lattice-points-inside-a-circle/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2201-2300.md)

统计至少落入一个圆内部或边界上的整数坐标点。

## 按水平截线合并圆内格点的位集

按圆心上下的整数偏移枚举行。由半径平方减去纵向偏移平方，再向下开平方得到该行横向可达距离。将这段连续整数坐标编码成位集并入对应行。

## 为什么成立

固定纵坐标后，圆内格点的横坐标是一个闭整数区间。按位或形成各圆截线并集，每一位最多计数一次，汇总所有行就是所求。

## Python 3 实现

```python
from math import isqrt


class Solution:
    def countLatticePoints(self, circles):
        rows = {}
        for x, y, r in circles:
            for d in range(-r, r + 1):
                h = isqrt(r * r - d * d)
                mask = ((1 << (2 * h + 1)) - 1) << (x - h)
                rows[y + d] = rows.get(y + d, 0) | mask
        return sum(row.bit_count() for row in rows.values())
```

时间为 O((Σr + n)⌈W/w⌉)，W 为坐标宽度，w 为机器字长，辅助空间为 O(H⌈W/w⌉)，H 为坐标高度。

## 边界与验证

使用整数平方根保留恰好在圆周上的点。题中半径不超过圆心坐标，左端非负，可以直接移位。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

几何 · 数组 · 哈希表 · 数学

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
