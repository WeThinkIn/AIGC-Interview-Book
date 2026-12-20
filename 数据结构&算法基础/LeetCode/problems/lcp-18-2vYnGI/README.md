# LCP 18. 早餐组合

[力扣中国站原题](https://leetcode.cn/problems/2vYnGI/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/LCP.md)

各选一份主食和饮料，求总价不超过预算的组合数。

## 对饮料价格做频数前缀和

按饮料价格计数，做前缀和后可直接读出不超过某个预算的饮料款数。逐份主食查询剩余预算并累加。

## 为什么成立

固定主食后，合法饮料恰为价格不大于剩余预算的所有款式。每个组合只有一份主食，因此各项互不重叠。

## Python 3 实现

```python
from itertools import accumulate


class Solution:
    def breakfastNumber(self, staple, drinks, x):
        counts = [0] * (x + 1)
        for p in drinks:
            if p <= x:
                counts[p] += 1
        prefix = list(accumulate(counts))
        return sum(prefix[x - p] for p in staple if p <= x) % 1000000007
```

时间为 O(m+n+x)，x 为预算，辅助空间为 O(x)。

## 边界与验证

相同价格的不同款式均需计数。主食已超过预算时跳过，避免误用负下标。

本地通过 2 组公开输入和 75 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 双指针 · 二分查找 · 排序

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
