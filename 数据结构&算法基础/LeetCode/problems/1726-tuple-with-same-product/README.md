# 1726. 同积元组

[力扣中国站原题](https://leetcode.cn/problems/tuple-with-same-product/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1701-1800.md)

从互异正整数中选取四个不同元素，统计前两项乘积等于后两项乘积的有序四元组。

## 把无序数对按乘积分组

统计各乘积对应的无序对数 c，先选有先后的两组得到 c(c−1) 种，再乘上两组各自交换顺序的四种排法。

## 为什么成立

两个不同的等积对若共享某项，约去这个正数后另一项也相等，与数对不同矛盾。因此组内任意两个不同数对都合法，四种内部排列互异。

## Python 3 实现

```python
from collections import Counter
from itertools import combinations


class Solution:
    def tupleSameProduct(self, nums):
        freq = Counter(x * y for x, y in combinations(nums, 2))
        return sum(c * (c - 1) for c in freq.values()) * 4
```

时间为 O(n²) 期望，辅助空间为 O(n²)。

## 边界与验证

只出现一次的乘积没有贡献。这个论证需要数组元素为正且互不重复。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 哈希表 · 计数

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
