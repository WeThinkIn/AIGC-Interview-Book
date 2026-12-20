# 2382. 删除操作后的最大子段和

[力扣中国站原题](https://leetcode.cn/problems/maximum-segment-sum-after-removals/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2301-2400.md)

数组每次删去一个位置，返回各次删除后仍连续的非空片段中最大元素和，空数组按零计算。

## 倒序恢复元素，只在连续段两端保存长度与和

从全空状态逆序恢复。恢复位置的左右邻居若存在，一定是各自片段的边界。利用边界记录的长度找到新段两端，并将两段之和与当前值合并。

## 为什么成立

尚未恢复的位置长度为零，因此沿它左右只可能看到未恢复位置或有效端点。旧内部状态即使过期也不会再被查询。所有值为正，合并只会增大总和，故只需用新段更新历史最大值。

## Python 3 实现

```python
class Solution:
    def maximumSegmentSum(self, nums, removeQueries):
        n = len(nums)
        sums = [0] * n
        length = [0] * n
        ans = [0] * n
        best = 0
        for i in range(n - 1, -1, -1):
            ans[i] = best
            x = removeQueries[i]
            l = length[x - 1] if x else 0
            r = length[x + 1] if x + 1 < n else 0
            total = nums[x]
            if l:
                total += sums[x - 1]
            if r:
                total += sums[x + 1]
            start, end = x - l, x + r
            length[start] = length[end] = l + r + 1
            sums[start] = sums[end] = total
            if total > best:
                best = total
        return ans
```

时间为 O(n)，辅助空间为 O(n)。

## 边界与验证

要先记录当前最大和再恢复元素，才能与正序删除后的时间点一致。最左和最右位置需要单独判断邻居是否存在。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

并查集 · 数组 · 有序集合 · 前缀和

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
