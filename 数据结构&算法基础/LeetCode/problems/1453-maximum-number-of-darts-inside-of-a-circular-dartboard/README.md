# 1453. 圆形靶内的最大飞镖数量

[力扣中国站原题](https://leetcode.cn/problems/maximum-number-of-darts-inside-of-a-circular-dartboard/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1401-1500.md)

将半径固定的圆放到平面任意位置，求圆内或圆周上最多能覆盖多少支飞镖。

## 枚举圆周上的两点并用整数比较距离

固定两个圆周点，把第一点移到原点，第二点记作向量 v，令 D 为它的模长平方。两候选圆心都是 v 的一半加减其垂向量的一半乘以 √((4r²−D)/D)。对每个落点分别判断两圆。

## 为什么成立

若能覆盖至少两个点，可先平移到至少一个点在圆周上，再绕该点转动至另一点也在圆周上而不丢失原覆盖。对点 p，展开圆内条件得到其模长平方减去与 v 的点积不超过带符号的叉积乘上述根式。先分符号再比较平方，可精确处理相切。

## Python 3 实现

```python
class Solution:
    def numPoints(self, darts, r):
        best = 1
        for i, (a, b) in enumerate(darts):
            near = []
            for x, y in darts:
                u, v = x - a, y - b
                d = u * u + v * v
                if d <= 4 * r * r:
                    near.append((u, v, d))
            if len(near) <= best:
                continue
            for x, y in darts[i + 1 :]:
                dx, dy = x - a, y - b
                gap = dx * dx + dy * dy
                q = 4 * r * r - gap
                if q < 0:
                    continue
                plus = minus = 0
                for u, v, d in near:
                    lhs = d - u * dx - v * dy
                    cross = dx * v - dy * u
                    diff = lhs * lhs * gap - cross * cross * q
                    if lhs <= 0:
                        plus += cross >= 0 or diff >= 0
                        minus += cross <= 0 or diff >= 0
                    elif diff <= 0:
                        plus += cross > 0
                        minus += cross < 0
                best = max(best, plus, minus)
                if best == len(darts):
                    return best
        return best
```

时间为 O(n³)，辅助空间为 O(n)。

## 边界与验证

不同落点互异，不会出现零分母。相距超过直径的点对直接跳过。若无可行点对，单点仍可被覆盖。

本地通过 2 组公开输入和 82 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

几何 · 数组 · 数学

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
