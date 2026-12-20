# 2455. 可被三整除的偶数的平均值

[力扣中国站原题](https://leetcode.cn/problems/average-value-of-even-numbers-that-are-divisible-by-three/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2401-2500.md)

对所有能被三整除的偶数求平均值并向下取整，没有符合条件的数则返回零。

## 筛选六的倍数后求整除平均值

扫描数组，只把六的倍数加入累计和并计一次，最后对累计和与数量做整数除法。

## 为什么成立

二与三互质，一个数同时被二和三整除恰好等价于它能被六整除。对保留下来的所有元素求和再除以个数就是要求的平均值。

## Python 3 实现

```python
class Solution:
    def averageValue(self, nums):
        total = count = 0
        for x in nums:
            if x % 6 == 0:
                count += 1
                total += x
        return total // count if count else 0
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

数量为零时直接返回零，避免除以零。重复的数都有独立权重。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 数学

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
