# LCP 03. 机器人大冒险

[力扣中国站原题](https://leetcode.cn/problems/programmable-robot/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/LCP.md)

机器人重复向上或向右移动，判断能否在碰到障碍之前抵达目标。

## 将坐标折回一个指令周期

记录单个周期的全部经过点以及横纵总位移。查询任意坐标时减去两轴都可容纳的最大完整周期数，再查剩余坐标是否在集合中。

## 为什么成立

路径单调前进，完整周期的位移固定。周期内任一前缀至少有一轴尚未走满，整周期末端等价于下一轮起点，因此取最大周期数后查表准确。

## Python 3 实现

```python
class Solution:
    def robot(self, command, obstacles, x, y):
        dx = dy = 0
        path = {(0, 0)}
        for c in command:
            if c == "U":
                dy += 1
            else:
                dx += 1
            path.add((dx, dy))

        def hit(a, b):
            turns = min(a // dx, b // dy)
            return (a - turns * dx, b - turns * dy) in path

        if not hit(x, y):
            return False
        return not any(a <= x and b <= y and hit(a, b) for a, b in obstacles)
```

时间为 期望 O(L+m)，L 为指令长度，m 为障碍数，辅助空间为 O(L)。

## 边界与验证

目标不可达时立即返回假。超过目标任一坐标的障碍都不可能在抵达之前遇到。

本地通过 3 组公开输入和 75 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 哈希表 · 模拟

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
