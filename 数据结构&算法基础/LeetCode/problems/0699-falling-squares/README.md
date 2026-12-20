# 699. 掉落的方块

[力扣中国站原题](https://leetcode.cn/problems/falling-squares/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0601-0700.md)

[本题判题记录](https://leetcode.cn/problems/falling-squares/submissions/764153993/)已核对 48/48 个用例。运行时间 86 ms，击败 **81.03%**，内存 21.2 MB，击败 32.76%。 [查看同语言对比](../../官方判题.md)

依次落下若干正方形，返回每次落定后的全局最大高度。

## 离散化端点后用线段树查询并覆盖区间

把左右端点排序去重，线段树的叶子代表相邻端点间的半开区间。查询方块覆盖区域的最高点，加边长后把整个区域改成新的顶面高度。

## 为什么成立

两个端点之间的支撑高度总是一致，离散化不会丢失信息。方块底边先碰到最高支撑点，顶面在整个覆盖范围内等高。区间赋值完成后根节点就是当前所有方块的最高点。

## Python 3 实现

```python
class Solution:
    def fallingSquares(self, positions):
        points = sorted({x for a, s in positions for x in (a, a + s)})
        rank = {x: i for i, x in enumerate(points)}
        n = len(points) - 1
        peak = [0] * (4 * n)
        tag = [0] * (4 * n)

        def push(p):
            if tag[p]:
                peak[2 * p] = peak[2 * p + 1] = tag[2 * p] = tag[2 * p + 1] = tag[p]
                tag[p] = 0

        def query(p, l, r, a, b):
            if a <= l and r <= b or tag[p]:
                return peak[p]
            m = (l + r) // 2
            value = 0
            if a < m:
                value = query(p * 2, l, m, a, b)
            if m < b:
                value = max(value, query(p * 2 + 1, m, r, a, b))
            return value

        def set_range(p, l, r, a, b, value):
            if a <= l and r <= b:
                peak[p] = tag[p] = value
                return
            push(p)
            m = (l + r) // 2
            if a < m:
                set_range(p * 2, l, m, a, b, value)
            if m < b:
                set_range(p * 2 + 1, m, r, a, b, value)
            peak[p] = max(peak[2 * p], peak[2 * p + 1])

        out = []
        for x, s in positions:
            a, b = rank[x], rank[x + s]
            height = query(1, 0, n, a, b) + s
            set_range(1, 0, n, a, b, height)
            out.append(peak[1])
        return out
```

时间为 O(n log n)，辅助空间为 O(n)。

## 边界与验证

左右端点相接但没有正宽度交集时不能相互支撑。延迟标记表示整个区间高度一致，部分查询可以直接返回。

本地通过 2 组公开输入和 52 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

线段树 · 数组 · 有序集合

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
