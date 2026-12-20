# 2404. 出现最频繁的偶数元素

[力扣中国站原题](https://leetcode.cn/problems/most-frequent-even-element/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2401-2500.md)

找出现次数最多的偶数，次数相同时选数值最小的，若不存在则返回负一。

## 按频数与数值的反向次序选偶数

只对偶数计数，以出现次数和数值相反数组成比较键，选择最大的键。

## 为什么成立

第一维使高频元素优先，第二维仅在同频时比较，让数值更小的偶数胜出。奇数没有被计数，不会成为候选。

## Python 3 实现

```python
from collections import Counter


class Solution:
    def mostFrequentEven(self, nums):
        freq = Counter(x for x in nums if x % 2 == 0)
        return max(freq, key=lambda x: (freq[x], -x), default=-1)
```

时间为 O(n)，辅助空间为 O(d)，d 为不同偶数个数。

## 边界与验证

零也是偶数。频数表为空时使用负一作为缺省返回值。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 哈希表 · 计数

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
