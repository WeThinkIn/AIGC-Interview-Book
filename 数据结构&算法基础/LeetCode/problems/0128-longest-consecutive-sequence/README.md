# 128. 最长连续序列

[中国站原题](https://leetcode.cn/problems/longest-consecutive-sequence/) · 哈希 · 中等 · [Python 3 源码](solution.py) · [题单](../../README.md)

[本题判题记录](https://leetcode.cn/problems/longest-consecutive-sequence/submissions/764026882/)已核对 85/85 个用例。运行时间 46 ms，击败 **77.49%**，内存 35.9 MB，击败 53.99%。 [查看同语言对比](../../官方判题.md)

求无序整数数组中最长连续整数段的长度，输入顺序不影响答案。

## 只从没有前驱的数字开始扩展

先去重。只有当 x−1 不在集合中，才从 x 开始依次探测 x+1、x+2。用第一个缺失值减去起点得到长度。

## 为什么成立

每个连续段恰有一个最小值。从这个值出发可以覆盖整段，其余元素只检查一次前驱，所以所有内层探测的总次数与不同数字的个数同阶。

## Python 3

```python
class Solution:
    def longestConsecutive(self, nums: list[int]) -> int:
        values = set(nums)
        best = 0
        for start in values:
            if start - 1 in values:
                continue
            end = start + 1
            while end in values:
                end += 1
            if end - start > best:
                best = end - start
        return best
```

时间为 期望 O(n)，辅助空间为 O(n)。

## 边界与验证

枚举起点时也必须遍历去重后的集合。大量重复起点会让同一段被反复扫描。

本地已核对 3 组公开输入和 45 组补充用例。已核对力扣中国站的判题结果。 [核对记录](verification.json)

[上一题 · 字母异位词分组](../0049-group-anagrams/README.md) · [下一题 · 移动零](../0283-move-zeroes/README.md)
