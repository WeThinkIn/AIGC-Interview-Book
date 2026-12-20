# 436. 寻找右区间

[力扣中国站原题](https://leetcode.cn/problems/find-right-interval/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0401-0500.md)

[本题判题记录](https://leetcode.cn/problems/find-right-interval/submissions/764049407/)已核对 21/21 个用例。运行时间 17 ms，击败 **94.22%**，内存 24.2 MB，击败 37.34%。 [查看同语言对比](../../官方判题.md)

为每个区间找到起点不小于它的终点且起点最小的区间，返回原下标。

## 二分定位不小于右端点的首个起点

记录每个起点对应的原位置，排序所有起点。按原区间顺序对各自右端点执行下界查询。

## 为什么成立

有序起点中左侧插入位置之前的值都小于目标，该位置若存在就给出了最小的可行起点。题设起点唯一，映射可确定原下标。

## Python 3 实现

```python
from bisect import bisect_left


class Solution:
    def findRightInterval(self, intervals):
        ids = {a: i for i, (a, b) in enumerate(intervals)}
        starts = sorted(ids)
        ans = []
        for a, b in intervals:
            i = bisect_left(starts, b)
            ans.append(ids[starts[i]] if i < len(starts) else -1)
        return ans
```

时间为 O(n log n)，辅助空间为 O(n)。

## 边界与验证

找不到时返回 −1。零长度区间可以选择自身。

本地通过 3 组公开输入和 65 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

数组 · 二分查找 · 排序

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
