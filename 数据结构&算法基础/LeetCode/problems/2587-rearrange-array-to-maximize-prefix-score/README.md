# 2587. 重排数组以得到最大前缀分数

[力扣中国站原题](https://leetcode.cn/problems/rearrange-array-to-maximize-prefix-score/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2501-2600.md)

重排数组，使和严格为正的前缀数量最多。

## 降序排列同时最大化每个前缀

按降序排列后逐项累加，遇到第一个非正前缀就返回此前的项数。

## 为什么成立

固定长度时选最大的若干项能取得最大的和，降序同时实现所有长度的上界。一旦当前和非正，剩下的项都非正，后面再也无法变正。

## Python 3 实现

```python
class Solution:
    def maxScore(self, nums):
        nums.sort(reverse=True)
        total = 0
        for i, x in enumerate(nums):
            total += x
            if total <= 0:
                return i
        return len(nums)
```

时间为 O(n log n)，辅助空间为 O(n)，来自排序。

## 边界与验证

零不能计为正值。如果所有前缀都为正，返回数组长度。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

贪心 · 数组 · 前缀和 · 排序

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
