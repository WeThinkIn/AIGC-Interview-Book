# 1480. 一维数组的动态和

[力扣中国站原题](https://leetcode.cn/problems/running-sum-of-1d-array/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1401-1500.md)

返回每个下标对应的从首项到当前项的和。

## 逐项累加得到所有前缀和

从左向右累加，按顺序将每次的累计值写入结果。

## 为什么成立

前 i 项的和加上第 i+1 项就是新的前缀和，每个输入只需参与一次更新。

## Python 3 实现

```python
from itertools import accumulate


class Solution:
    def runningSum(self, nums):
        return list(accumulate(nums))
```

时间为 O(n)，辅助空间为 O(1)，不含输出。

## 边界与验证

数组中可以有负数，累计值不要求单调。

本地通过 3 组公开输入和 82 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 前缀和

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
