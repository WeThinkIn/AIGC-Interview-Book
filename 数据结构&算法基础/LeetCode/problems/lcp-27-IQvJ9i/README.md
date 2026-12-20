# LCP 27. 黑盒光线反射

[力扣中国站原题](https://leetcode.cn/problems/IQvJ9i/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/LCP.md)

矩形边界上有可开关的小孔，给定入射方向，返回光线最先遇到的已打开出口。

## 把孔位与反射方向组成有向循环

令周长 P=2(m+n)。按顺时针编号，斜率为正时下一孔是 −i 对 P 取模，斜率为负时是 2m−i 对 P 取模。普通边反射会换斜率，角点原路返回。预处理所有合法状态所属的循环及位置。

## 为什么成立

每个状态的反射前驱和后继唯一，因此分成互不相交的循环。每个循环用整数位集合记录打开的孔，找到当前位置之后的第一个置位，没有就回到第一个置位。L 为循环长度，w 为机器字位数。

## Python 3 实现

```python
class BlackBox:
    def __init__(self, n: int, m: int):
        p = 2 * (m + n)
        corners = {0: -1, m: 1, m + n: -1, 2 * m + n: 1}
        self.positions = [{} for _ in range(p)]
        self.loops = []
        self.active = []
        for start in range(p):
            for slope in (-1, 1):
                if slope in self.positions[start] or corners.get(start, slope) != slope:
                    continue
                line = []
                ident = len(self.loops)
                hole, direction = start, slope
                while direction not in self.positions[hole]:
                    self.positions[hole][direction] = (ident, len(line))
                    line.append(hole)
                    hole = (-hole if direction == 1 else 2 * m - hole) % p
                    if hole not in corners:
                        direction = -direction
                self.loops.append(line)
                self.active.append(0)

    def open(self, index: int, direction: int) -> int:
        positions = self.positions[index]
        for loop, pos in positions.values():
            self.active[loop] |= 1 << pos
        loop, pos = positions[direction]
        hits = self.active[loop]
        after = hits & (-2 << pos)
        chosen = after or hits
        k = (chosen & -chosen).bit_length() - 1
        return self.loops[loop][k]

    def close(self, index: int) -> None:
        for loop, pos in self.positions[index].values():
            self.active[loop] &= ~(1 << pos)
```

时间为 预处理 O(P)，单次 O(⌈L/w⌉) 字操作，辅助空间为 O(P)。

## 边界与验证

同一个孔可能处在两个入射状态，开关要同步更新。查找时必须排除当前起点，绕一圈后仍可从原孔射出。

本地通过 2 组公开输入和 240 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

设计 · 线段树 · 数学 · 有序集合

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
