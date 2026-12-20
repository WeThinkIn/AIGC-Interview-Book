# 1551. 使数组中所有元素相等的最小操作数

[力扣中国站原题](https://leetcode.cn/problems/minimum-operations-to-make-array-equal/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1501-1600.md)

对前 n 个正奇数组成的数组，每步从一项转移一给另一项，求全部相等的最少次数。

## 对均值以下的奇数求差值和

数组总和为 n²，因此最终每项等于 n。只需计算前半部分所有低于 n 的数到 n 的缺口之和。

## 为什么成立

每步最多填一个单位缺口，总缺口与总盈余相等，逐个转移便能达到下界。前半部分有 m 个奇数，其和为 m²，缺口为 m(n−m)，即 n² 除以四向下取整。

## Python 3 实现

```python
class Solution:
    def minOperations(self, n):
        return n * n // 4
```

时间为 O(1)，辅助空间为 O(1)。

## 边界与验证

n 为奇数时中间值已经等于均值，不需要操作。单元素结果为零。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数学

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
