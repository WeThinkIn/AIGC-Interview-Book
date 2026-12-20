# 1438. 绝对差不超过限制的最长连续子数组

[力扣中国站原题](https://leetcode.cn/problems/longest-continuous-subarray-with-absolute-diff-less-than-or-equal-to-limit/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1401-1500.md)

求任意两个元素之差的绝对值都不超过 limit 的最长连续子数组。

## 双单调队列维护极差

用一对单调队列保存窗口最大和最小值的候选下标。极差超限时，把左端移到两个极值中位置较早者之后。

## 为什么成立

最大绝对差就是最大值减最小值。较早极值仍在窗口中时两个极值都在，故这些起点一定无效。移除后重新检查，得到当前右端点下的最早合法起点。

## Python 3 实现

```python
from collections import deque


class Solution:
    def longestSubarray(self, nums, limit):
        hi, lo = deque(), deque()
        left = best = 0
        for i, x in enumerate(nums):
            while hi and nums[hi[-1]] <= x:
                hi.pop()
            while lo and nums[lo[-1]] >= x:
                lo.pop()
            hi.append(i)
            lo.append(i)
            while nums[hi[0]] - nums[lo[0]] > limit:
                left = min(hi[0], lo[0]) + 1
                if hi[0] < left:
                    hi.popleft()
                if lo[0] < left:
                    lo.popleft()
            best = max(best, i - left + 1)
        return best
```

时间为 O(n)，辅助空间为 O(n)。

## 边界与验证

相等的值可只保留较新的下标。极值可能多次变化，必须循环收缩到合法。

本地通过 3 组公开输入和 82 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

队列 · 数组 · 有序集合 · 滑动窗口

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
