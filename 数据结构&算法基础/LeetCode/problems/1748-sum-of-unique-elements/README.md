# 1748. 唯一元素的和

[力扣中国站原题](https://leetcode.cn/problems/sum-of-unique-elements/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1701-1800.md)

求数组中恰好出现一次的所有数之和。

## 按频次筛选只出现一次的数

先完成频次统计，再对次数等于一的键求和。

## 为什么成立

每种值只有一个计数项，筛选后保留的正是所有唯一值，既不漏算也不重复计入。

## Python 3 实现

```python
from collections import Counter


class Solution:
    def sumOfUnique(self, nums):
        return sum(x for x, c in Counter(nums).items() if c == 1)
```

时间为 O(n) 期望，辅助空间为 O(u)，u 为不同数值数。

## 边界与验证

所有元素都重复时空和为零。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 哈希表 · 计数

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
