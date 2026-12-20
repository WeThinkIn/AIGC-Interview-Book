# 689. 三个无重叠子数组的最大和

[力扣中国站原题](https://leetcode.cn/problems/maximum-sum-of-3-non-overlapping-subarrays/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0601-0700.md)

[本题判题记录](https://leetcode.cn/problems/maximum-sum-of-3-non-overlapping-subarrays/submissions/764153397/)已核对 43/43 个用例。运行时间 20 ms，击败 **93.10%**，内存 21.8 MB，击败 51.72%。 [查看同语言对比](../../官方判题.md)

选出三个互不重叠的定长窗口，使总和最大，同分取字典序最小的起点组。

## 同步滑动三个窗口并保留最优前缀

把三个相邻窗口一起向右移动。先更新第一个窗口的历史最大值，再尝试接入第二个窗口，最后用最优窗口对接入第三个。

## 为什么成立

三个当前窗口依次相邻，历史记录的结束位置只可能更早，因此更新顺序天然保证互不重叠。任一最优解都会在第三个窗口走到其起点时被考虑。

## Python 3 实现

```python
from itertools import islice


class Solution:
    def maxSumOfThreeSubarrays(self, nums, k):
        a = sum(islice(nums, k))
        b = sum(islice(nums, k, 2 * k))
        c = sum(islice(nums, 2 * k, 3 * k))
        one, two, three = a, a + b, a + b + c
        i = 0
        pair = (0, k)
        ans = [0, k, 2 * k]
        for end in range(3 * k, len(nums)):
            a += nums[end - 2 * k] - nums[end - 3 * k]
            b += nums[end - k] - nums[end - 2 * k]
            c += nums[end] - nums[end - k]
            start = end - 3 * k + 1
            if a > one:
                i, one = start, a
            if one + b > two:
                pair, two = (i, start + k), one + b
            if two + c > three:
                ans, three = [*pair, start + 2 * k], two + c
        return ans
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

各层最优下标按扫描次序不会后退。相等时保留旧答案，便可得到字典序最小的三元组。

本地通过 2 组公开输入和 52 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

数组 · 动态规划 · 前缀和 · 滑动窗口

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
