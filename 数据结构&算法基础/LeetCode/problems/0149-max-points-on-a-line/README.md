# 149. 直线上最多的点数

[力扣中国站原题](https://leetcode.cn/problems/max-points-on-a-line/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0101-0200.md)

[本题判题记录](https://leetcode.cn/problems/max-points-on-a-line/submissions/764038380/)已核对 43/43 个用例。运行时间 20 ms，击败 **93.63%**，内存 19.1 MB，击败 86.77%。 [查看同语言对比](../../官方判题.md)

给定互不相同的平面整数点，求一条直线最多经过多少个点。

## 以最早的点为原点统计整数方向

固定一个基准点，将后方各点的方向向量约去最大公因数，统一方向符号，统计相同向量出现的次数并计入基准点。

## 为什么成立

穿过同一基准点的两条直线重合，当且仅当它们有相同的规范化方向。取最优直线上输入次序最早的点作基准时，其余点都会被计入。

## Python 3 实现

```python
from math import gcd


class Solution:
    def maxPoints(self, points):
        best = 1
        for i, (x, y) in enumerate(points):
            if len(points) - i <= best:
                break
            count = {}
            for j in range(i + 1, len(points)):
                u, v = points[j]
                a, b = u - x, v - y
                d = gcd(a, b)
                if a < 0 or (a == 0 and b < 0):
                    d = -d
                slope = (a // d, b // d)
                count[slope] = count.get(slope, 1) + 1
                if count[slope] > best:
                    best = count[slope]
        return best
```

时间为 O(n² log C)，C 为坐标差的最大绝对值加一，辅助空间为 O(n)。

## 边界与验证

垂直线也要统一正负。剩余点总数不超过已有答案时可以结束。

本地通过 2 组公开输入和 100 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

几何 · 数组 · 哈希表 · 数学

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
