# 1240. 铺瓷砖

[力扣中国站原题](https://leetcode.cn/problems/tiling-a-rectangle-with-the-fewest-squares/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1201-1300.md)

用整数边长正方形不重不漏地铺满给定矩形，求最少使用的正方形数。

## 搜索最低空位并合并镜像轮廓

令 w 为较短边，记录每列自下而上已铺高度。取最左的最低空位，按从大到小尝试所有可以覆盖它的正方形，缓存每种轮廓及其镜像的最少已用块数。

## 为什么成立

该空位下方已经填满，左侧更低层的格子也已占用或越界，因此覆盖它的下一块只能从该处起铺。尝试全部可行边长覆盖所有铺法。相同轮廓之后可用的铺法相同，较贵前缀可剪去。

## Python 3 实现

```python
class Solution:
    def tilingRectangle(self, n, m):
        if n > m:
            n, m = m, n
        if n == m:
            return 1
        best = n * m
        seen = {}

        def place(h, used):
            nonlocal best
            if used >= best:
                return
            y = min(h)
            if y == m:
                best = used
                return
            key = min(h, h[::-1])
            if seen.get(key, best) <= used:
                return
            seen[key] = used
            i = h.index(y)
            end = i
            while end < n and h[end] == y and end - i < m - y:
                end += 1
            for size in range(end - i, 0, -1):
                after = h[:i] + (y + size,) * size + h[i + size :]
                place(after, used + 1)

        place((0,) * n, 0)
        return best
```

时间为 指数级搜索，单次扩展至多 O(w²)，辅助空间为 O(Sw+nmw)，S 为见过的轮廓数。

## 边界与验证

不要求某一条切线贯穿整块矩形，这一点能处理十一乘十三等无法仅靠直线分割得到最优解的输入。

本地通过 3 组公开输入和 88 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

回溯

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
