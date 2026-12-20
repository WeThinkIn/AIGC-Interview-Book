# 1413. 逐步求和得到正数的最小值

[力扣中国站原题](https://leetcode.cn/problems/minimum-value-to-get-positive-step-by-step-sum/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1401-1500.md)

选择最小正整数作为起始值，使依次加上数组元素后每一步都至少为一。

## 用前缀和的最低点确定最小起始值

从零开始累积数组，找出包含空前缀在内的最小和。把最低点平移到一，需要加上的量就是最小起始值。

## 为什么成立

每个前缀都给出一个下界，即一减去该前缀和。最小前缀和产生最大的下界，取到它时所有条件同时满足。

## Python 3 实现

```python
from itertools import accumulate


class Solution:
    def minStartValue(self, nums):
        return 1 - min(accumulate(nums, initial=0))
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

空前缀必须加入比较，否则所有前缀和都为正时可能给出非正起始值。

本地通过 3 组公开输入和 65 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 前缀和

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
