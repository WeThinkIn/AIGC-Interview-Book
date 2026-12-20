# 2101. 引爆最多的炸弹

[力扣中国站原题](https://leetcode.cn/problems/detonate-the-maximum-bombs/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2101-2200.md)

给定平面上带半径的点，一点可激活其覆盖范围内的其他点，求从单点出发最多能激活多少点。

## 用位集计算有向图的传递闭包

用平方距离建立每个点的一步可达集合，包含它自己。枚举中转点 k，把已经能到 k 的各个集合与 k 的可达集合合并。

## 为什么成立

依次允许一个新中转点时，所有新增路径都可在该中转点拆成前后两段。按位或完成整组扩展，所有中转点处理完后就得到每个起点的全部可达点。

## Python 3 实现

```python
class Solution:
    def maximumDetonation(self, bombs):
        n = len(bombs)
        reach = []
        for a, b, r in bombs:
            mask = 0
            for j, (x, y, _) in enumerate(bombs):
                if (a - x) ** 2 + (b - y) ** 2 <= r * r:
                    mask |= 1 << j
            reach.append(mask)
        for k in range(n):
            bit = 1 << k
            for i in range(n):
                if reach[i] & bit:
                    reach[i] |= reach[k]
        return max(mask.bit_count() for mask in reach)
```

时间为 O(n²⌈n/w⌉)，w 为机器字长，辅助空间为 O(n⌈n/w⌉) 个机器字。

## 边界与验证

各点半径不同，可达关系有方向。圆周上的点也应包含在内。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

深度优先搜索 · 广度优先搜索 · 图 · 几何

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
