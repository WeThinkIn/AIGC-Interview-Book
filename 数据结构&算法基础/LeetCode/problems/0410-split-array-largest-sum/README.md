# 410. 分割数组的最大值

[力扣中国站原题](https://leetcode.cn/problems/split-array-largest-sum/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0401-0500.md)

[本题判题记录](https://leetcode.cn/problems/split-array-largest-sum/submissions/764048357/)已核对 35/35 个用例。运行时间 2 ms，击败 **81.57%**，内存 19.1 MB，击败 89.25%。 [查看同语言对比](../../官方判题.md)

把非负数组分为恰好 k 个连续非空子数组，让其中最大的子数组和最小。

## 二分最大段和并贪心检查段数

在最大单项和全数组总和之间二分允许上限。按顺序尽量把元素装入当前段，超过上限才新开一段，统计所需最少段数。

## 为什么成立

元素非负，贪心的每段末端都不会早于其他合法划分对应的末端，因此段数最少。若段数不足 k，还可继续分割且不会增大段和。

## Python 3 实现

```python
class Solution:
    def splitArray(self, nums, k):
        lo, hi = max(nums), sum(nums)
        while lo < hi:
            mid = (lo + hi) // 2
            parts = 1
            total = 0
            for x in nums:
                if total + x > mid:
                    parts += 1
                    if parts > k:
                        break
                    total = 0
                total += x
            if parts <= k:
                hi = mid
            else:
                lo = mid + 1
        return lo
```

时间为 O(n log(S+1))，S 为元素总和，辅助空间为 O(1)。

## 边界与验证

只在超过上限时新开段。若允许负数，延长区间可能降低总和，这套检查就不成立。

本地通过 2 组公开输入和 65 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

贪心 · 数组 · 二分查找 · 动态规划

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
