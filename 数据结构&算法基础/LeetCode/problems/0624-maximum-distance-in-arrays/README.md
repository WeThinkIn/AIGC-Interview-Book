# 624. 数组列表中的最大距离

[力扣中国站原题](https://leetcode.cn/problems/maximum-distance-in-arrays/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0601-0700.md)

[本题判题记录](https://leetcode.cn/problems/maximum-distance-in-arrays/submissions/764149887/)已核对 136/136 个用例。运行时间 30 ms，击败 **53.62%**，内存 34.7 MB，击败 56.16%。 [查看同语言对比](../../官方判题.md)

从两个不同的有序数组各取一项，使差的绝对值最大。

## 先比较当前端点，再更新历史极值

只保留已经看过的数组中的最小值和最大值。新数组的最大值与旧最小值比较，新最小值与旧最大值比较，最后更新两个极值。

## 为什么成立

固定较晚出现的数组后，最远的跨数组数对只可能由新旧两侧相反方向的极值组成。按此顺序比较保证两个值不来自同一数组。

## Python 3 实现

```python
class Solution:
    def maxDistance(self, arrays):
        lo, hi = arrays[0][0], arrays[0][-1]
        best = 0
        for i in range(1, len(arrays)):
            row = arrays[i]
            best = max(best, row[-1] - lo, hi - row[0])
            lo = min(lo, row[0])
            hi = max(hi, row[-1])
        return best
```

时间为 O(m)，m 为数组个数，辅助空间为 O(1)。

## 边界与验证

不能先把新端点放进历史数据，否则同一数组的极差可能被误计。

本地通过 2 组公开输入和 52 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

贪心 · 数组

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
