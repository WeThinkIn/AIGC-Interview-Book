# 209. 长度最小的子数组

[力扣中国站原题](https://leetcode.cn/problems/minimum-size-subarray-sum/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0201-0300.md)

[本题判题记录](https://leetcode.cn/problems/minimum-size-subarray-sum/submissions/764039657/)已核对 23/23 个用例。运行时间 17 ms，击败 **73.57%**，内存 30.3 MB，击败 12.61%。 [查看同语言对比](../../官方判题.md)

在正整数数组中找出和至少为目标值的最短非空连续段长度。

## 在满足下界时收缩正数窗口

扩展右边界并维护窗口和。一旦达到目标，就记录长度并删掉左端，直到窗口重新低于目标。

## 为什么成立

所有元素都是正数。删除左端只会减小总和，已经满足约束的左端以后只可能形成更长的窗口，因此可以永久丢弃。

## Python 3 实现

```python
class Solution:
    def minSubArrayLen(self, target, nums):
        left = total = 0
        best = len(nums) + 1
        for right, x in enumerate(nums):
            total += x
            while total >= target:
                if right - left + 1 < best:
                    best = right - left + 1
                total -= nums[left]
                left += 1
        return best if best <= len(nums) else 0
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

没有满足条件的区间返回零。若存在负数，这一收缩规则就失去单调性。

本地通过 3 组公开输入和 100 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

数组 · 二分查找 · 前缀和 · 滑动窗口

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
