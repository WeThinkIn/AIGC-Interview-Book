# 674. 最长连续递增序列

[力扣中国站原题](https://leetcode.cn/problems/longest-continuous-increasing-subsequence/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0601-0700.md)

[本题判题记录](https://leetcode.cn/problems/longest-continuous-increasing-subsequence/submissions/764152459/)已核对 35/35 个用例。运行时间 3 ms，击败 **58.00%**，内存 20 MB，击败 99.17%。 [查看同语言对比](../../官方判题.md)

求原数组中最长的严格递增连续段。

## 维护以当前位置结尾的递增长度

相邻两项严格上升时延长当前段，否则从当前项重新开始，每轮更新最大值。

## 为什么成立

每个连续递增段都有唯一结束位置，扫描到此位置时维护的长度就是能在这里结束的最大长度。

## Python 3 实现

```python
class Solution:
    def findLengthOfLCIS(self, nums):
        best = run = 1
        for i in range(1, len(nums)):
            run = run + 1 if nums[i] > nums[i - 1] else 1
            if run > best:
                best = run
        return best
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

相等也要截断。数组至少有一项，初始长度为一。

本地通过 2 组公开输入和 52 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

数组

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
