# 2549. 统计桌面上的不同数字

[力扣中国站原题](https://leetcode.cn/problems/count-distinct-numbers-on-board/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2501-2600.md)

从 n 开始，反复添加能使已有数除后余一的正整数，求最终不同数字的个数。

## 顺次引入前一个整数

只要当前整数至少为三，就能选它的前一个整数。沿着这条链一直添加到二。

## 为什么成立

一作为除数永远余零，大于当前值的除数对至少为二的数也不可能余一。因此当 n 至少为二时，所有可能的数恰是二到 n。

## Python 3 实现

```python
class Solution:
    def distinctIntegers(self, n):
        return max(n - 1, 1)
```

时间为 O(1)，辅助空间为 O(1)。

## 边界与验证

起始数为一时只能保留这一种数。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 哈希表 · 数学 · 模拟

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
