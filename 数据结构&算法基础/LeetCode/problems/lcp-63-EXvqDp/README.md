# LCP 63. 弹珠游戏

[力扣中国站原题](https://leetcode.cn/problems/EXvqDp/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/LCP.md)

弹珠从边缘垂直打入，可能顺时针或逆时针转向。求不超过指定步数就能入洞的全部起点。

## 沿非角落的空白边缘向内发射

给棋盘四周补一圈出界标记，用方向编号和位移量模拟每条射线。每次进入新格后立即处理出界、落洞或转向。

## 为什么成立

每个格子的转向规则都是方向上的一一映射。给定一个格子和离开方向可以唯一反推出进入方向及上一格。因此不同起点无法汇入同一有向状态，来自边界的射线也不会进入封闭循环。所有射线合计经过的有向状态不超过格子数的四倍。

## Python 3 实现

```python
class Solution:
    def ballGame(self, num, plate):
        h, w = len(plate), len(plate[0])
        if min(h, w) < 2:
            return []
        step = w + 2
        line = "#" * step + "".join("#" + row + "#" for row in plate) + "#" * step
        delta = (1, step, -1, -step)
        ans = []

        def shoot(r, c, d):
            p = (r + 1) * step + c + 1
            if line[p] != ".":
                return
            for _ in range(num):
                p += delta[d]
                tile = line[p]
                if tile == ".":
                    continue
                if tile == "#":
                    return
                if tile == "O":
                    ans.append([r, c])
                    return
                d = (d + (1 if tile == "E" else -1)) & 3

        for i in range(1, h - 1):
            shoot(i, 0, 0)
            shoot(i, w - 1, 2)
        for j in range(1, w - 1):
            shoot(0, j, 1)
            shoot(h - 1, j, 3)
        return ans
```

时间为 O(hw)，辅助空间为 O(hw)。

## 边界与验证

只允许从非角落的空地发射。恰好最后一步落入洞中也算成功，落在转向器上时只更新方向，不额外消耗步数。

本地通过 3 组公开输入和 150 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

深度优先搜索 · 广度优先搜索 · 图 · 拓扑排序

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
