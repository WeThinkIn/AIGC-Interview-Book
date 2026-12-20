# 532. 数组中的 k-diff 数对

[力扣中国站原题](https://leetcode.cn/problems/k-diff-pairs-in-an-array/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0501-0600.md)

[本题判题记录](https://leetcode.cn/problems/k-diff-pairs-in-an-array/submissions/764054047/)已核对 60/60 个用例。运行时间 3 ms，击败 **90.38%**，内存 20.6 MB，击败 34.62%。 [查看同语言对比](../../官方判题.md)

统计绝对差等于 k 的不同数值对。

## 按数对的较小端点计数

差为正时先去重，只检查每个数加 k 后是否存在。差为零则统计至少出现两次的值。

## 为什么成立

每个正差数对都有唯一较小端点，因而不会正反各计一次。零差时两个下标必须不同，频次至少为二恰是必要且充分条件。

## Python 3 实现

```python
from collections import Counter


class Solution:
    def findPairs(self, nums, k):
        if k == 0:
            return sum(v > 1 for v in Counter(nums).values())
        distinct = set(nums)
        return sum(x + k in distinct for x in distinct)
```

时间为 O(n) 期望，辅助空间为 O(d)，d 为不同数值个数。

## 边界与验证

不能把数对出现的次数直接累加，同一个值对只算一组。

本地通过 3 组公开输入和 50 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

数组 · 哈希表 · 双指针 · 二分查找

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
