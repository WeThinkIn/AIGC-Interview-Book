# 874. 模拟行走机器人

[力扣中国站原题](https://leetcode.cn/problems/walking-robot-simulation/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0801-0900.md)

机器人按指令转向或前进，遇到障碍就停在前一格，求走过的最远位置到原点的距离平方。

## 用坐标集合判断障碍，直线段只比较端点

用四个方向向量表示朝向，把障碍坐标放进集合。前进时逐格检查能否进入，整条前进指令完成后更新最远距离。

## 为什么成立

沿固定方向前进时，距离平方是步数的凸二次函数，区间最大值一定出现在两端。起点已在前一次记录，因此每次只比较终点即可。c 为指令数，每次最多走九步，b 为障碍数。

## Python 3 实现

```python
class Solution:
    def robotSim(self, commands, obstacles):
        blocked = set(map(tuple, obstacles))
        directions = ((0, 1), (1, 0), (0, -1), (-1, 0))
        x = y = facing = best = 0
        for command in commands:
            if command < 0:
                facing = (facing + (1 if command == -1 else -1)) % 4
                continue
            dx, dy = directions[facing]
            for _ in range(command):
                if (x + dx, y + dy) in blocked:
                    break
                x += dx
                y += dy
            best = max(best, x * x + y * y)
        return best
```

时间为 期望 O(c+b)，辅助空间为 O(b)。

## 边界与验证

原点可能本身是障碍，机器人仍能从原点出发。检查的是准备进入的位置。

本地通过 3 组公开输入和 42 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 哈希表 · 模拟

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
