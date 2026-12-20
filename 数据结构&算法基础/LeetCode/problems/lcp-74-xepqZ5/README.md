# LCP 74. 最强祝福力场

[力扣中国站原题](https://leetcode.cn/problems/xepqZ5/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/LCP.md)

给出若干轴对齐的正方形，边界也算覆盖，求同一点能同时被多少个正方形覆盖。

## 扫描正方形左右边界，维护纵向覆盖峰值

全部坐标乘二，得到整数边界。把每个正方形的左边界作为加入事件，右边界作为移除事件。离散化纵坐标，用线段树维护每个纵向闭区间的覆盖增量和全局最大值。

## 为什么成立

任意一组具有公共交集的正方形，都覆盖交集的左下角。该点横纵坐标分别来自某个左边界和下边界，所以只检查事件横坐标和离散端点即可。

## Python 3 实现

```python
class Solution:
    def fieldOfGreatestBlessing(self, forceField):
        events, ys = [], set()
        for x, y, side in forceField:
            lo, hi = 2 * y - side, 2 * y + side
            ys.update((lo, hi))
            events.append((2 * x - side, -1, lo, hi))
            events.append((2 * x + side, 1, lo, hi))
        index = {x: i for i, x in enumerate(sorted(ys))}
        size = len(ys)
        best = [0] * (size * 4)
        lazy = [0] * (size * 4)

        def update(i, a, b, l, r, val):
            if l <= a and b <= r:
                lazy[i] += val
                best[i] += val
                return
            mid = (a + b) // 2
            if l <= mid:
                update(i * 2, a, mid, l, r, val)
            if r > mid:
                update(i * 2 + 1, mid + 1, b, l, r, val)
            best[i] = lazy[i] + max(best[i * 2], best[i * 2 + 1])

        answer = 0
        for _, kind, lo, hi in sorted(events):
            update(1, 0, size - 1, index[lo], index[hi], -kind)
            answer = max(answer, best[1])
        return answer
```

时间为 O(n log n)，辅助空间为 O(n)。

## 边界与验证

横坐标相同时先加入再移除，这样仅在边或角接触的正方形才能同时计数。

本地通过 2 组公开输入和 120 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)



[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
