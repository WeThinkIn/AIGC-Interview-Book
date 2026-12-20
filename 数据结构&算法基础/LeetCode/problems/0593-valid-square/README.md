# 593. 有效的正方形

[力扣中国站原题](https://leetcode.cn/problems/valid-square/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0501-0600.md)

[本题判题记录](https://leetcode.cn/problems/valid-square/submissions/764148951/)已核对 257/257 个用例。运行时间 0 ms，击败 **100.00%**，内存 19.3 MB，击败 25.88%。 [查看同语言对比](../../官方判题.md)

判断无序给出的四个平面点能否形成非退化正方形。

## 检查四条等边与两条对角线的平方长度

计算六个点对的距离平方并排序，要求四条短边相等且非零，两个长距离均为短距离平方值的两倍。

## 为什么成立

若两条长线共享端点，其余三点之间就必须全是短线，形成非退化等边三角形。整数坐标三角形的面积是半整数，而边长平方为正整数的等边三角形面积是无理数，故不可能。两条长线因此连接不同点对。固定一条对角线后，另两点只能是以两端为圆心、边长为半径的两个圆的交点，恰好构成正方形。

## Python 3 实现

```python
from itertools import combinations


class Solution:
    def validSquare(self, p1, p2, p3, p4):
        dist = sorted(
            (a - c) ** 2 + (b - d) ** 2
            for (a, b), (c, d) in combinations((p1, p2, p3, p4), 2)
        )
        return 0 < dist[0] == dist[3] and dist[4] == dist[5] == 2 * dist[0]
```

时间为 O(1)，辅助空间为 O(1)。

## 边界与验证

距离平方保留大小关系且避免浮点误差，先排除零边长才能拒绝重合点。

本地通过 3 组公开输入和 50 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

几何 · 数学

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
