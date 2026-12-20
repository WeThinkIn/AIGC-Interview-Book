# 1824. 最少侧跳次数

[力扣中国站原题](https://leetcode.cn/problems/minimum-sideway-jumps/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1801-1900.md)

从中间跑道出发，避开各位置的障碍，用最少的侧跳次数抵达终点。

## 滚动维护抵达三条跑道的最小侧跳数

初始在中间跑道代价为零，另外两条为一。每个位置先清除受阻的直行状态，再用所有可达跑道的最低代价加一更新其余可用跑道。

## 为什么成立

到达该位置后，要么留在直行的跑道，要么从某条可用跑道横跳一次。任意两条跑道都可直接侧跳，多次横跳只会增加代价。

## Python 3 实现

```python
class Solution:
    def minSideJumps(self, obstacles):
        a, b, c = 1, 0, 1
        inf = len(obstacles) + 1
        for x in obstacles:
            if x == 1:
                a = inf
            elif x == 2:
                b = inf
            elif x == 3:
                c = inf
            v = min(a, b, c) + 1
            if x != 1 and v < a:
                a = v
            if x != 2 and v < b:
                b = v
            if x != 3 and v < c:
                c = v
        return min(a, b, c)
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

遇到障碍必须先把对应状态置为不可达，不能从障碍所在位置出发横跳。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

贪心 · 数组 · 动态规划

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
