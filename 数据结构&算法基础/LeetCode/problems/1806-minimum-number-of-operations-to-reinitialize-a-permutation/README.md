# 1806. 还原排列的最少操作步数

[力扣中国站原题](https://leetcode.cn/problems/minimum-number-of-operations-to-reinitialize-a-permutation/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1801-1900.md)

按固定规则交织排列的前后两半，求回到初始排列所需的最少正操作数。

## 跟踪位置一在模 n−1 下的倍增周期

首尾固定，内部位置 i 会移动到 2i 对 n−1 取余的位置。从位置一出发持续倍增，第一次回到一时返回操作次数。

## 为什么成立

重复 t 次后每个内部位置都乘上相同的 2 的 t 次幂再取余。位置一复原要求该乘数模 n−1 等于一，这也足以让所有位置复原。

## Python 3 实现

```python
class Solution:
    def reinitializePermutation(self, n):
        if n == 2:
            return 1
        p, steps = 2, 1
        while p != 1:
            p = 2 * p % (n - 1)
            steps += 1
        return steps
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

n 等于二时没有内部位置，但题目要求正操作次数，所以返回一。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 数学 · 模拟

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
