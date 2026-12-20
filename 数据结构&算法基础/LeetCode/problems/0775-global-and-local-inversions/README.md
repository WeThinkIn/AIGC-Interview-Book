# 775. 全局倒置与局部倒置

[力扣中国站原题](https://leetcode.cn/problems/global-and-local-inversions/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0701-0800.md)

判断一个排列的全局逆序对数量和相邻逆序对数量是否相同。

## 检查每个值相对排序位置的偏移

顺序检查每一项和它在升序排列中应处下标的距离，只要有一项偏移超过一就判否。

## 为什么成立

值 v 若比下标 i 大至少二，后方至少有两个更小的数，必有一个不相邻。偏小至少二时前方同理。反过来若偏移都至多一，相距至少二的 i、j 满足 aᵢ≤i+1≤j−1≤aⱼ，无法逆序。

## Python 3 实现

```python
class Solution:
    def isIdealPermutation(self, nums):
        return all(abs(i - v) <= 1 for i, v in enumerate(nums))
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

推导依赖值恰好是零到 n−1 的排列，任意数组要改用前缀最大值判断。

本地通过 2 组公开输入和 45 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 数学

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
