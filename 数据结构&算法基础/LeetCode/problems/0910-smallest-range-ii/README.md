# 910. 最小差值 II

[力扣中国站原题](https://leetcode.cn/problems/smallest-range-ii/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0901-1000.md)

每个数必须加 k 或减 k，求最后的最小极差。

## 枚举升序数组的加减分界

从全体同向调整的极差开始，依次尝试对一个前缀加 k、剩余后缀减 k。用原数组的两端及分界两侧确定新极值。

## 为什么成立

若较小者减 k 而较大者加 k，交换两者的调整方向后，新值都在原先两个结果之间，极差不会增加。反复交换即可得到前加后减的最优方案。

## Python 3 实现

```python
class Solution:
    def smallestRangeII(self, nums, k):
        nums.sort()
        lo, hi = nums[0], nums[-1]
        ans = hi - lo
        for i in range(1, len(nums)):
            a = min(lo + k, nums[i] - k)
            b = max(hi - k, nums[i - 1] + k)
            ans = min(ans, b - a)
        return ans
```

时间为 O(n log n)，辅助空间为 O(n)，含排序临时空间。

## 边界与验证

不能把每个数自由调整到中间值。单元素无须分界，极差为零。

本地通过 3 组公开输入和 75 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

贪心 · 数组 · 数学 · 排序

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
