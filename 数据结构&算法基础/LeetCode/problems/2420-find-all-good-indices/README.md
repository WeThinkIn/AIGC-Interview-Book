# 2420. 找到所有好下标

[力扣中国站原题](https://leetcode.cn/problems/find-all-good-indices/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2401-2500.md)

找出所有下标，要求它前面 k 个数非递增，后面 k 个数非递减。

## 预计算右侧非递减长度并顺扫左侧连续段

倒序计算每个位置开始的最长非递减连续长度。正序枚举中心点时同步维护截至中心前一位的非递增长度，两个长度均达标就记录。

## 为什么成立

一个长度为 k 的区间单调，等价于靠近中心的那端存在至少 k 个满足相应顺序的连续元素。左边在 i−1 结束，右边从 i+1 开始，两次检查互不影响。

## Python 3 实现

```python
class Solution:
    def goodIndices(self, nums, k):
        n = len(nums)
        right = [1] * n
        for i in range(n - 2, -1, -1):
            if nums[i] <= nums[i + 1]:
                right[i] = right[i + 1] + 1
        ans = []
        length = 1
        for i in range(1, n - k):
            if i >= 2:
                length = length + 1 if nums[i - 2] >= nums[i - 1] else 1
            if length >= k and right[i + 1] >= k:
                ans.append(i)
        return ans
```

时间为 O(n)，辅助空间为 O(n)。

## 边界与验证

中心点本身不参与比较。k 为一时单个数总是单调，所有两边都有元素的下标都可返回。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 动态规划 · 前缀和

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
