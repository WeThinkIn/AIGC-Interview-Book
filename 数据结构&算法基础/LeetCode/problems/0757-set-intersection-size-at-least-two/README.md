# 757. 设置交集大小至少为2

[力扣中国站原题](https://leetcode.cn/problems/set-intersection-size-at-least-two/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0701-0800.md)

选择尽量少的整数，使每个闭区间中至少包含两个已选数。

## 按右端点贪心补最靠右的两个数

右端点升序排列，右端相同时左端较大的先处理。只记录已选的最大两个数，根据当前区间已覆盖零个、一个或至少两个来补数。

## 为什么成立

后面的区间右端不会更小，把当前必须新增的数尽量右移仍在当前区间内，也不会降低它们对后续区间的覆盖能力。因而补最右的可用位置是安全的。

## Python 3 实现

```python
class Solution:
    def intersectionSizeTwo(self, intervals):
        a = b = -1
        size = 0
        for left, right in sorted(intervals, key=lambda r: (r[1], -r[0])):
            if left > b:
                a, b = right - 1, right
                size += 2
            elif left > a:
                a, b = b, right
                size += 1
        return size
```

时间为 O(n log n)，辅助空间为 O(n)。

## 边界与验证

同右端先处理较窄区间，避免只缺一个数时重复添加已经选过的右端点。题设左端非负。

本地通过 3 组公开输入和 45 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

贪心 · 数组 · 排序

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
