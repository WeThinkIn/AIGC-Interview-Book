# 1546. 和为目标值且不重叠的非空子数组的最大数目

[力扣中国站原题](https://leetcode.cn/problems/maximum-number-of-non-overlapping-subarrays-with-sum-equals-target/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1501-1600.md)

选择尽量多的互不重叠非空子数组，要求每段和都等于目标。

## 用前缀和选出最早结束的合法区间

记录自上个选定区间结束以来的前缀和。只要首次发现合法结束位置就选下该段，并从下一项重新累计。

## 为什么成立

用最早结束的合法区间替换任一最优解中的第一段，都不会减少后续可用空间。重复应用这个交换过程可得到同样多的区间。

## Python 3 实现

```python
class Solution:
    def maxNonOverlapping(self, nums, target):
        seen = {0}
        prefix = ans = 0
        for v in nums:
            prefix += v
            if prefix - target in seen:
                ans += 1
                prefix = 0
                seen = {0}
            else:
                seen.add(prefix)
        return ans
```

时间为 O(n) 期望，辅助空间为 O(n)。

## 边界与验证

目标为零时先查后插可排除空段。数组中有负数也不影响前缀差判断。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

贪心 · 数组 · 哈希表 · 前缀和

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
