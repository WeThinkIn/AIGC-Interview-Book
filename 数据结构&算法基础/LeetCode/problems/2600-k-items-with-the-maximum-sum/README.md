# 2600. K 件物品的最大和

[力扣中国站原题](https://leetcode.cn/problems/k-items-with-the-maximum-sum/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2501-2600.md)

在值为一、零和负一的三类物品中恰好选 k 件，使总和最大。

## 先取正一，再算必须选择的负一

先取允许的最多正一，用零补位，只有正一和零都不够时才使用负一。

## 为什么成立

若选入了较小值而还有未用的更大值，交换后总和会严格增加。因此最优解按值从大到小取满。

## Python 3 实现

```python
class Solution:
    def kItemsWithMaximumSum(self, numOnes, numZeros, numNegOnes, k):
        return min(k, numOnes) - max(0, k - numOnes - numZeros)
```

时间为 O(1)，辅助空间为 O(1)。

## 边界与验证

题目保证物品总量足够，负一的实际使用量可以从缺口直接推出。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

贪心 · 数学

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
