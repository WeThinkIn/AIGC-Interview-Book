# 1512. 好数对的数目

[力扣中国站原题](https://leetcode.cn/problems/number-of-good-pairs/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1501-1600.md)

统计下标 i 小于 j 且两位置数值相等的配对数。

## 按值分组统计无序下标对

先按数值统计出现次数，再对每组计算从中选择两个不同位置的方案数。

## 为什么成立

相同值的 f 个位置能组成 f(f−1)/2 个无序对。较小下标总能放在前面，每个合法下标对只属于一个分组。

## Python 3 实现

```python
from collections import Counter


class Solution:
    def numIdenticalPairs(self, nums):
        return sum(f * (f - 1) // 2 for f in Counter(nums).values())
```

时间为 O(n) 期望，辅助空间为 O(u)，u 为不同值数量。

## 边界与验证

只出现一次的数贡献零。所有数字相同时结果就是全部位置对数。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 哈希表 · 数学 · 计数

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
