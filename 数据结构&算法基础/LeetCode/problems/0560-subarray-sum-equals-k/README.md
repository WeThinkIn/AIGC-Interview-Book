# 560. 和为 K 的子数组

[中国站原题](https://leetcode.cn/problems/subarray-sum-equals-k/) · 子串 · 中等 · [Python 3 源码](solution.py) · [题单](../../README.md)

[本题判题记录](https://leetcode.cn/problems/subarray-sum-equals-k/submissions/764027253/)已核对 93/93 个用例。运行时间 27 ms，击败 **97.00%**，内存 21.6 MB，击败 72.42%。 [查看同语言对比](../../官方判题.md)

求连续子数组中，元素和恰好等于 k 的非空区间数量。

## 按出现次数记录前缀和

设当前前缀和为 S。若某个更早的前缀和等于 S−k，中间这段和就等于 k。因此先累加此前 S−k 的出现次数，再登记 S。

## 为什么成立

每个区间由唯一的一对前缀位置确定，在扫描到右端时恰好计数一次。初始前缀和 0 出现一次，对应从数组开头起算的区间。

## Python 3

```python
class Solution:
    def subarraySum(self, nums: list[int], k: int) -> int:
        count = {0: 1}
        prefix = answer = 0
        for value in nums:
            prefix += value
            answer += count.get(prefix - k, 0)
            count[prefix] = count.get(prefix, 0) + 1
        return answer
```

时间为 期望 O(n)，辅助空间为 O(n)。

## 边界与验证

当 k 为 0 时，先登记再查表会多算空区间。含负数时，向右扩展也可能减小区间和。

本地已核对 2 组公开输入和 45 组补充用例。已核对力扣中国站的判题结果。 [核对记录](verification.json)

[上一题 · 找到字符串中所有字母异位词](../0438-find-all-anagrams-in-a-string/README.md) · [下一题 · 滑动窗口最大值](../0239-sliding-window-maximum/README.md)
