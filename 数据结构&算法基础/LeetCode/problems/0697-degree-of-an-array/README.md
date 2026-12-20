# 697. 数组的度

[力扣中国站原题](https://leetcode.cn/problems/degree-of-an-array/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0601-0700.md)

[本题判题记录](https://leetcode.cn/problems/degree-of-an-array/submissions/764153872/)已核对 89/89 个用例。运行时间 19 ms，击败 **70.37%**，内存 20.4 MB，击败 92.59%。 [查看同语言对比](../../官方判题.md)

求与原数组最高出现频次相同的最短连续子数组长度。

## 在频次刷新时同步维护最短跨度

记录每个值第一次出现的位置和当前频次。若某个值刷新最高频次，就用它的新跨度重置答案；若追平，则尝试缩短。

## 为什么成立

包含某值全部出现位置的最短区间必然从它第一次出现到最后一次出现。左右边界恰好在该值达到最终频次时就已知，逐项更新就能得到所有最高频值中的最小跨度。

## Python 3 实现

```python
class Solution:
    def findShortestSubArray(self, nums):
        starts = {}
        counts = {}
        degree = 0
        best = len(nums)
        for i, x in enumerate(nums):
            first = starts.setdefault(x, i)
            seen = counts.get(x, 0) + 1
            counts[x] = seen
            if seen > degree:
                degree, best = seen, i - first + 1
            elif seen == degree:
                best = min(best, i - first + 1)
        return best
```

时间为 O(n) 期望，辅助空间为 O(d)，d 为不同值个数。

## 边界与验证

频次严格增大时旧的较短区间可能不再合格，必须重置而不能继续取小。

本地通过 2 组公开输入和 52 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

数组 · 哈希表

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
