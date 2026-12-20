# 1036. 逃离大迷宫

[力扣中国站原题](https://leetcode.cn/problems/escape-a-large-maze/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1001-1100.md)

在边长一百万的网格中只有少量障碍，判断起点能否经四方向移动到终点。

## 从两端分别判断是否被有限障碍围住

有限障碍能够围住的最大角落呈阶梯三角形，容纳至多 b(b−1)/2 格。从两端各搜索一次，遇见对方或访问数超过上限就视为该方向通过。

## 为什么成立

借助两条相邻外边界围堵最节省障碍。用斜向相接的 b 个障碍逐层阻断时，里面最多留下 b−1 到一格的各行。两端若均未被封入小区域，稀疏障碍也不足以横跨整张网格把大区域分开。

## Python 3 实现

```python
class Solution:
    def isEscapePossible(self, blocked, source, target):
        walls = set(map(tuple, blocked))
        limit = len(walls) * (len(walls) - 1) // 2

        def open_area(start, goal):
            seen = {start}
            q = [start]
            for i, j in q:
                if len(seen) > limit:
                    return True
                for x, y in ((i + 1, j), (i - 1, j), (i, j + 1), (i, j - 1)):
                    if not (0 <= x < 1000000 and 0 <= y < 1000000):
                        continue
                    spot = x, y
                    if spot == goal:
                        return True
                    if spot not in walls and spot not in seen:
                        seen.add(spot)
                        q.append(spot)
            return False

        a, b = tuple(source), tuple(target)
        return open_area(a, b) and open_area(b, a)
```

时间为 期望 O(b²+1)，b 为障碍数，辅助空间为 O(b²+1)。

## 边界与验证

两点可能处于同一小区域，先找到对方也算成功。只检查起点会漏掉终点被围住的情形。

本地通过 2 组公开输入和 75 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

深度优先搜索 · 广度优先搜索 · 数组 · 哈希表

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
