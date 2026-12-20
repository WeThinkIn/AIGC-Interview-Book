# 1620. 网络信号最好的坐标

[力扣中国站原题](https://leetcode.cn/problems/coordinate-with-maximum-network-quality/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1601-1700.md)

在非负整数坐标中选择总网络信号最强的位置，多解时返回字典序最小坐标。

## 从各信号塔向有正贡献的整点累加

逐塔扫描可能产生正贡献的整点，用距离平方判断半径，再将每座塔分别向下取整后的信号累加。最终先按总分降序再按坐标升序取首项。

## 为什么成立

超过塔参数减一的距离时贡献不足一，可直接忽略。所有塔在 0 到 50 的坐标范围内，投影到该范围不会增大到任一塔的距离，因而无需考虑更远坐标。

## Python 3 实现

```python
from math import sqrt


class Solution:
    def bestCoordinate(self, towers, radius):
        scores = {}
        bound = radius * radius
        for x, y, q in towers:
            if not q:
                continue
            span = min(radius, q - 1)
            for i in range(max(0, x - span), min(50, x + span) + 1):
                for j in range(max(0, y - span), min(50, y + span) + 1):
                    d = (x - i) ** 2 + (y - j) ** 2
                    if d <= bound:
                        v = int(q / (1 + sqrt(d)))
                        if v:
                            scores[i, j] = scores.get((i, j), 0) + v
        return list(min(scores, key=lambda p: (-scores[p], p), default=(0, 0)))
```

时间为 O(t·(1+R)²)，R 为半径，辅助空间为 O(51²)。

## 边界与验证

所有塔强度都为零时没有任何正分项，应返回原点。每座塔必须在相加前单独取整。

本地通过 3 组公开输入和 66 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 枚举

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
