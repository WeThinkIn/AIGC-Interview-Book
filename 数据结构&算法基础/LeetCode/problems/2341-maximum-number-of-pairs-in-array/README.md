# 2341. 数组能形成多少数对

[力扣中国站原题](https://leetcode.cn/problems/maximum-number-of-pairs-in-array/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2301-2400.md)

反复取走两个相同的数字，求能形成的最多数对和剩余数字数。

## 统计出现奇数次的数字种类

统计每种数字的出现次数，出现奇数次的每种数字都会最后剩一个。原长度减去剩余量再整除二，得到配对数。

## 为什么成立

每一对只消耗同一种值的两个副本，各种值之间互不影响。对同一数字反复配对后剩余量恰好是频数除以二的余数。

## Python 3 实现

```python
from collections import Counter


class Solution:
    def numberOfPairs(self, nums):
        left = sum(x % 2 for x in Counter(nums).values())
        return [(len(nums) - left) // 2, left]
```

时间为 O(n)，辅助空间为 O(d)，d 为不同值个数。

## 边界与验证

返回顺序为配对数在前，剩余元素数在后。零与普通数处理一致。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 哈希表 · 计数

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
