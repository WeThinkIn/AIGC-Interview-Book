# 350. 两个数组的交集 II

[力扣中国站原题](https://leetcode.cn/problems/intersection-of-two-arrays-ii/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0301-0400.md)

[本题判题记录](https://leetcode.cn/problems/intersection-of-two-arrays-ii/submissions/764045571/)已核对 61/61 个用例。运行时间 0 ms，击败 **100.00%**，内存 19.1 MB，击败 85.50%。 [查看同语言对比](../../官方判题.md)

计算两个整数数组的多重集交集，重复元素要按较少的出现次数保留。

## 用较短数组记录每个数剩余的匹配次数

统计较短数组的频次，按顺序扫描另一数组。只要当前数字在频次表中还有余量，就输出一次并消耗一个名额。

## 为什么成立

同一个值在扫描端有多少次机会、在计数端有多少个名额，实际配对数就等于二者中的较小值。不同值之间互不影响。

## Python 3 实现

```python
from collections import Counter


class Solution:
    def intersect(self, nums1, nums2):
        if len(nums1) > len(nums2):
            nums1, nums2 = nums2, nums1
        remaining = Counter(nums1)
        out = []
        for v in nums2:
            if remaining[v]:
                out.append(v)
                remaining[v] -= 1
        return out
```

时间为 期望 O(m+n)，辅助空间为 O(min(m,n))。

## 边界与验证

频次归零后不能继续添加该数。题目不要求结果排序，无需付出排序开销。

本地通过 2 组公开输入和 64 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

数组 · 哈希表 · 双指针 · 二分查找

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
