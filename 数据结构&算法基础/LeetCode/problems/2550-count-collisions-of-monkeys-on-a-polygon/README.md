# 2550. 猴子碰撞的方法数

[力扣中国站原题](https://leetcode.cn/problems/count-collisions-of-monkeys-on-a-polygon/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2501-2600.md)

多边形上每只猴子向相邻顶点移动，求至少发生一次碰撞的走法数。

## 扣除全体同向的两种走法

每只猴子独立选方向，总数为二的 n 次幂。减去全体顺时针和全体逆时针。

## 为什么成立

方向并非全同时，沿环必遇到一对彼此朝向的相邻猴子，它们会在边上相撞。同向走时所有猴子间距保持不变。

## Python 3 实现

```python
class Solution:
    def monkeyMove(self, n):
        return (pow(2, n, 1000000007) - 2) % 1000000007
```

时间为 O(log n)，辅助空间为 O(1)。

## 边界与验证

快速模幂后再取一次模，处理减二后的负值。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

递归 · 数学

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
