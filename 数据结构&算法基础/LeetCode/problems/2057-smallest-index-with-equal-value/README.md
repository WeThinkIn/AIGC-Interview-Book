# 2057. 值相等的最小索引

[力扣中国站原题](https://leetcode.cn/problems/smallest-index-with-equal-value/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2001-2100.md)

找出元素值等于其下标模十的最小下标。

## 逐项比较下标的个位数字

按下标从零开始枚举，用生成器寻找第一个满足余数条件的位置。

## 为什么成立

遍历顺序与下标大小一致，遇到的第一个合法位置之前没有其他合法下标，因此它一定最小。

## Python 3 实现

```python
class Solution:
    def smallestEqual(self, nums):
        return next((i for i, x in enumerate(nums) if i % 10 == x), -1)
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

没有任何匹配时使用默认值负一。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
