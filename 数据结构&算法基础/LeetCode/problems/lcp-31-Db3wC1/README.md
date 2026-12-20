# LCP 31. 变换的迷宫

[力扣中国站原题](https://leetcode.cn/problems/Db3wC1/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/LCP.md)

每一时刻可以移动或停留，临时和永久清除术各能用一次，判断能否在期限内到达出口。

## 把永久消除的位置保留到最后一次离开

用位集合表示每类状态可达的位置。每行多留一个空位防止水平移动时串行。对永久清除的位置，额外记录可以一直停留的两种状态，分别对应临时卷轴尚在或已用。

## 为什么成立

若离开永久清除点后又回到它，中间绕行可替换为一直等待，既不增加用时也不多耗卷轴。因此只需记住尚未最终离开的清除点，最终离开后就能像普通状态一样转移。T 为时刻数。

## Python 3 实现

```python
class Solution:
    def escapeMaze(self, maze: list[list[str]]) -> bool:
        h, w = len(maze[0]), len(maze[0][0])
        if h + w - 2 >= len(maze):
            return False
        stride = w + 1
        valid = sum(((1 << w) - 1) << (i * stride) for i in range(h))
        goal = 1 << ((h - 1) * stride + w - 1)
        if goal == 1:
            return True

        def move(bits):
            return (
                bits | bits << 1 | bits >> 1 | bits >> stride | bits << stride
            ) & valid

        fresh, temp, fixed, both = 1, 0, 0, 0
        stay, stay_used = 0, 0
        for level in maze[1:]:
            floor = int("0".join(level)[::-1].replace(".", "1").replace("#", "0"), 2)
            a, b = move(fresh), move(temp)
            c, d = move(fixed | stay), move(both | stay_used)
            stay |= a
            stay_used |= b
            fresh = a & floor
            temp = a | (b & floor)
            fixed = c & floor
            both = c | (d & floor)
            if (fresh | temp | fixed | both | stay | stay_used) & goal:
                return True
        return False
```

时间为 O(T·hw) 含读取迷宫，辅助空间为 O(hw)。

## 边界与验证

可以原地不动。起点等于终点时在时刻 0 就成功。最短曼哈顿距离超过剩余步数时可以直接拒绝。

本地通过 3 组公开输入和 1264 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

深度优先搜索 · 广度优先搜索 · 数组 · 动态规划

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
