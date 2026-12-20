# 2006. 差的绝对值为 K 的数对数目

[力扣中国站原题](https://leetcode.cn/problems/count-number-of-pairs-with-absolute-difference-k/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2001-2100.md)

统计绝对差为给定正整数 k 的下标对数。

## 以较小值为起点配对频次

统计每个数的频次。枚举较小值 x，用其频次乘以 x+k 的频次后求和。

## 为什么成立

k 为正，每个合法数对都有唯一的较小值。两个值各任取一个出现位置就对应一个合法下标对，无需再除以二。

## Python 3 实现

```python
from collections import Counter


class Solution:
    def countKDifference(self, nums, k):
        freq = Counter(nums)
        return sum(c * freq.get(x + k, 0) for x, c in freq.items())
```

时间为 O(n) 期望，辅助空间为 O(U)，U 为不同值个数。

## 边界与验证

重复值按出现次数相乘。找不到对应大值时贡献为零。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 哈希表 · 计数

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
