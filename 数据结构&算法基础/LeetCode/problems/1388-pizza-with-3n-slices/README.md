# 1388. 3n 块披萨

[力扣中国站原题](https://leetcode.cn/problems/pizza-with-3n-slices/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1301-1400.md)

每轮自己取一块，两边各被拿走一块，求自己能获得的最大总大小。

## 拆开圆环后恰选三分之一的非相邻位置

将操作转为在圆环上恰选 n/3 个互不相邻的位置。首尾不能同时选，分别排除首项和末项做线性动态规划。选当前块时从前两项之前的状态转移。

## 为什么成立

相邻两块不可能都归自己。反过来，选定位置之间平均有两块未选块，必有一个间隔至少为二。先取这个间隔一端的选定块，去掉它和两邻块后，剩余选定块仍不相邻，可归纳构造取法。

## Python 3 实现

```python
class Solution:
    def maxSizeSlices(self, slices):
        count = len(slices) // 3

        def line(a):
            prev = [0] + [-float("inf")] * count
            older = prev
            for i, x in enumerate(a, 1):
                cur = prev.copy()
                for j in range(1, min(count, (i + 1) // 2) + 1):
                    cur[j] = max(prev[j], older[j - 1] + x)
                older, prev = prev, cur
            return prev[count]

        return max(line(slices[1:]), line(slices[:-1]))
```

时间为 O(n²)，n 为披萨块数，辅助空间为 O(n)。

## 边界与验证

必须恰好取够数量，不可达状态置为负无穷。仅剩三块时取最大的一块即可。

本地通过 2 组公开输入和 84 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

贪心 · 数组 · 动态规划 · 堆（优先队列）

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
