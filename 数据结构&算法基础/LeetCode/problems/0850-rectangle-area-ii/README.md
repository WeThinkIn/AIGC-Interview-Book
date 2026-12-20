# 850. 矩形面积 II

[力扣中国站原题](https://leetcode.cn/problems/rectangle-area-ii/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0801-0900.md)

求若干轴对齐矩形并集的总面积。

## 扫描线配合覆盖长度线段树

把每个矩形拆为进入与离开事件，按横坐标排序。纵坐标压缩后用线段树维护当前被覆盖的实际长度，乘以上一事件以来的横向距离并累加。

## 为什么成立

相邻事件之间没有矩形边界变化，整个竖条的并集面积就是宽度乘以纵向并集长度。整段覆盖次数为正时全段都有效，否则由左右孩子的有效长度求和，重复区域只计一次。

## Python 3 实现

```python
class Solution:
    def rectangleArea(self, rectangles):
        events = []
        ys = set()
        for x1, y1, x2, y2 in rectangles:
            events.append((x1, 1, y1, y2))
            events.append((x2, -1, y1, y2))
            ys.update((y1, y2))
        ys = sorted(ys)
        rank = {v: i for i, v in enumerate(ys)}
        m = len(ys) - 1
        count = [0] * (4 * m)
        length = [0] * (4 * m)

        def change(p, l, r, a, b, delta):
            if a <= l and r <= b:
                count[p] += delta
            else:
                mid = (l + r) // 2
                if a < mid:
                    change(2 * p, l, mid, a, b, delta)
                if b > mid:
                    change(2 * p + 1, mid, r, a, b, delta)
            if count[p]:
                length[p] = ys[r] - ys[l]
            elif r - l == 1:
                length[p] = 0
            else:
                length[p] = length[2 * p] + length[2 * p + 1]

        area = prev = 0
        for x, delta, a, b in sorted(events):
            area += (x - prev) * length[1]
            change(1, 0, m, rank[a], rank[b], delta)
            prev = x
        return area % 1000000007
```

时间为 O(n log n)，辅助空间为 O(n)。

## 边界与验证

多个事件横坐标相同时中间面积为零。线段树存的是原始坐标长度，不能直接使用离散下标之差。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

线段树 · 数组 · 有序集合 · 扫描线

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
