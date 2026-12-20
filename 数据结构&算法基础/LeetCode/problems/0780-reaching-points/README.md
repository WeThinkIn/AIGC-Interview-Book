# 780. 到达终点

[力扣中国站原题](https://leetcode.cn/problems/reaching-points/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0701-0800.md)

每次将一个正坐标增大为两个坐标之和，判断起点能否到达终点。

## 倒推唯一前驱并用取模合并重复减法

从目标向回推，较大坐标只能由上次加法产生，连续减去另一坐标的操作可以用取模合并。一项已达到起点时，检查另一项与起点的差能否被它整除。

## 为什么成立

正坐标保证上次改变的一定是目前较大者，且前驱唯一。两项都严格超过起点时，较小项必须还会变化，所以取模跳过的各次重复减法都无法成为终点。

## Python 3 实现

```python
class Solution:
    def reachingPoints(self, sx, sy, tx, ty):
        while tx > sx and ty > sy and tx != ty:
            if tx > ty:
                tx %= ty
            else:
                ty %= tx
        if tx == sx and ty >= sy:
            return (ty - sy) % sx == 0
        if ty == sy and tx >= sx:
            return (tx - sx) % sy == 0
        return False
```

时间为 O(log(max(tx,ty)))，辅助空间为 O(1)。

## 边界与验证

已有一项相等时不能继续取模。两个相等的正坐标没有合法正前驱，除非已能通过边界判断。

本地通过 3 组公开输入和 45 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数学 · 最大公约数 · 欧几里得算法

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
