# 713. 乘积小于 K 的子数组

[力扣中国站原题](https://leetcode.cn/problems/subarray-product-less-than-k/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0701-0800.md)

[本题判题记录](https://leetcode.cn/problems/subarray-product-less-than-k/submissions/764154637/)已核对 562/562 个用例。运行时间 26 ms，击败 **88.83%**，内存 21.1 MB，击败 94.04%。 [查看同语言对比](../../官方判题.md)

计算正整数数组中乘积严格小于 k 的非空连续段数量。

## 统计以每个位置结尾的有效后缀

扩展窗口时乘入当前数，乘积过大时不断整除左端并右移左边界。每轮把剩余窗口长度加到答案。

## 为什么成立

乘数都至少为一，从有效窗口左边再去掉任意元素都不会变得无效。因此每个合法后缀恰好按终点统计一次。

## Python 3 实现

```python
class Solution:
    def numSubarrayProductLessThanK(self, nums, k):
        if k <= 1:
            return 0
        value = 1
        left = answer = 0
        for right, x in enumerate(nums):
            value *= x
            while value >= k:
                value //= nums[left]
                left += 1
            answer += right - left + 1
        return answer
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

乘积等于 k 时也必须缩小窗口。k 不超过一时没有合法非空段，要先返回零。

本地通过 2 组公开输入和 100 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

数组 · 二分查找 · 前缀和 · 滑动窗口

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
