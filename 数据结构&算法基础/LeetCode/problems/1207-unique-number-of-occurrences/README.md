# 1207. 独一无二的出现次数

[力扣中国站原题](https://leetcode.cn/problems/unique-number-of-occurrences/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1201-1300.md)

判断数组中每个不同数的出现次数是否互不相同。

## 比较不同数与不同频次的数量

用哈希表统计 u 个不同值的频次，再对频次数值去重。

## 为什么成立

若有两种值的频次相同，去重后的数量一定比不同值个数小。反之，数量保持不变就说明没有任何重复频次。

## Python 3 实现

```python
from collections import Counter


class Solution:
    def uniqueOccurrences(self, arr):
        freq = Counter(arr)
        return len(set(freq.values())) == len(freq)
```

时间为 期望 O(n)，辅助空间为 O(u)。

## 边界与验证

单一数值不论出现多少次都满足条件。

本地通过 3 组公开输入和 68 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 哈希表

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
