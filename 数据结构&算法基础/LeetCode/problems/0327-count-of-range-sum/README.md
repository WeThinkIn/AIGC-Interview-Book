# 327. 区间和的个数

[力扣中国站原题](https://leetcode.cn/problems/count-of-range-sum/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0301-0400.md)

[本题判题记录](https://leetcode.cn/problems/count-of-range-sum/submissions/764044681/)已核对 68/68 个用例。运行时间 1317 ms，击败 **88.46%**，内存 42.6 MB，击败 57.05%。 [查看同语言对比](../../官方判题.md)

求元素和位于给定闭区间内的非空连续子数组数量。

## 统计落在指定值域中的历史前缀和

顺序扫描前缀和 s，在此前出现的前缀中查找数值介于 s−upper 和 s−lower 之间的个数。对前缀和离散化后，用树状数组维护频数。

## 为什么成立

每个非空子数组唯一对应一对先后出现的前缀和。把两者之差的限制移项，正好得到查询区间。先查询再插入可以保证起点早于终点。

## Python 3 实现

```python
from itertools import accumulate
from bisect import bisect_left, bisect_right


class Solution:
    def countRangeSum(self, nums, lower, upper):
        sums = list(accumulate(nums, initial=0))
        order = sorted(set(sums))
        positions = {v: i for i, v in enumerate(order, 1)}
        bit = [0] * (len(order) + 1)

        def query(i):
            total = 0
            while i:
                total += bit[i]
                i -= i & -i
            return total

        ans = 0
        for s in sums:
            hi = bisect_right(order, s - lower)
            lo = bisect_left(order, s - upper)
            ans += query(hi) - query(lo)
            i = positions[s]
            while i < len(bit):
                bit[i] += 1
                i += i & -i
        return ans
```

时间为 O(n log n)，辅助空间为 O(n)。

## 边界与验证

零前缀也要参与扫描。下边界用左插入点，上边界用右插入点，才能把两个端点都包括在内。

本地通过 2 组公开输入和 75 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

树状数组 · 线段树 · 数组 · 二分查找

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
