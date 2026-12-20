# 835. 图像重叠

[力扣中国站原题](https://leetcode.cn/problems/image-overlap/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0801-0900.md)

平移一张二值图像，使两张图中重合的一尽可能多。

## 用行位集匹配所有平移方向

把每一行压成一个整数。上下偏移决定哪几对行能重合，左右偏移转成按位移动，再对逐行按位与的结果统计置位数。

## 为什么成立

一个像素只在两张图对应位都为一时贡献一次。竖直和水平偏移各从负的边长减一到正的边长减一就已覆盖全部可能非空重叠。

## Python 3 实现

```python
class Solution:
    def largestOverlap(self, img1, img2):
        def encode(img):
            return [sum(x << j for j, x in enumerate(row)) for row in img]

        a, b = encode(img1), encode(img2)
        n = len(a)
        best = 0
        for dy in range(1 - n, n):
            pairs = list(zip(a[max(0, dy) :], b[max(0, -dy) :]))
            for dx in range(n):
                best = max(best, sum(((x << dx) & y).bit_count() for x, y in pairs))
                if dx:
                    best = max(best, sum(((x >> dx) & y).bit_count() for x, y in pairs))
        return best
```

时间为 O(n³) 个行位运算，题目每行至多三十位，辅助空间为 O(n) 个机器字。

## 边界与验证

水平越界的位会被另一行的零位自动滤掉。水平偏移为零时只计算一次。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 矩阵

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
