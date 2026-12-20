# 3933. 矩阵中的局部最大值 II

[力扣中国站原题](https://leetcode.cn/problems/largest-local-values-in-a-matrix-ii/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/3901-4000.md)

统计非零格子中，在以自身数值为半径的方形邻域内不存在更大值的格子，四个角不参与比较。

## 按值降序加入大于当前值的坐标，用列位集合查矩形

按值从大到小处理，树中只标记严格更大的格子。每行用位集合记录列，线段树维护若干行的按位或。中间各行查全宽，上下两条边各查去掉两端的列范围。

## 为什么成立

较大值的分布可按行范围合并，再与所需列掩码求交。三个矩形恰好覆盖题目要求的区域，先完成同值组的所有查询再加入，避免把等值误判为更大。

## Python 3 实现

```python
class Solution:
    def countLocalMaximums(self, matrix):
        h, w = len(matrix), len(matrix[0])
        size = 1 << (h - 1).bit_length()
        tree = [0] * (size * 2)
        groups = [[] for _ in range(201)]
        for i, row in enumerate(matrix):
            for j, x in enumerate(row):
                if x:
                    groups[x].append((i, j))

        def any_columns(lo, hi):
            lo = max(0, lo) + size
            hi = min(h, hi) + size
            mask = 0
            while lo < hi:
                if lo & 1:
                    mask |= tree[lo]
                    lo += 1
                if hi & 1:
                    hi -= 1
                    mask |= tree[hi]
                lo >>= 1
                hi >>= 1
            return mask

        total = 0
        for x in range(200, 0, -1):
            for i, j in groups[x]:
                mask = (1 << (j + x + 1)) - (1 << max(0, j - x))
                if any_columns(i - x + 1, i + x) & mask:
                    continue
                inner = (1 << (j + x)) - (1 << max(0, j - x + 1))
                if i >= x and tree[size + i - x] & inner:
                    continue
                if i + x < h and tree[size + i + x] & inner:
                    continue
                total += 1
            for i, j in groups[x]:
                p = size + i
                bit = 1 << j
                while p and not tree[p] & bit:
                    tree[p] |= bit
                    p >>= 1
        return total
```

时间为 O(hw log(h+1)) 次窄位集合运算，辅助空间为 O(hw)。

## 边界与验证

忽略的是原方形的四个角，不能裁剪到矩阵边界后再去掉新的角。h、w 和数值均不超过二百，位集合宽度有明确上限。

本地通过 3 组公开输入和 85 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 矩阵 · 前缀和

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
