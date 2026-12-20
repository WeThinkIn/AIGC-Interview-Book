# 275. H 指数 II

[力扣中国站原题](https://leetcode.cn/problems/h-index-ii/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0201-0300.md)

[本题判题记录](https://leetcode.cn/problems/h-index-ii/submissions/764043569/)已核对 83/83 个用例。运行时间 0 ms，击败 **100.00%**，内存 24.4 MB，击败 21.08%。 [查看同语言对比](../../官方判题.md)

论文引用次数已按非降序排列，求最大的 h 指数。

## 二分第一个达到后缀长度的引用数

在位置 i 检查该篇的引用数是否至少为 n−i。二分查找首个满足条件的位置，返回相应后缀长度。

## 为什么成立

向右移动时引用数不减，要求的后缀长度递减，判定具有单调性。引用数最高的 h 篇是长度为 h 的后缀，其最小值决定 h 是否可行。

## Python 3 实现

```python
class Solution:
    def hIndex(self, citations):
        n = len(citations)
        lo, hi = 0, n
        while lo < hi:
            mid = (lo + hi) // 2
            if citations[mid] >= n - mid:
                hi = mid
            else:
                lo = mid + 1
        return n - lo
```

时间为 O(log n)，辅助空间为 O(1)。

## 边界与验证

将 n 作为找不到时的哨兵下标，返回值自然为零，搜索时不会读取越界元素。

本地通过 2 组公开输入和 100 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

数组 · 二分查找

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
