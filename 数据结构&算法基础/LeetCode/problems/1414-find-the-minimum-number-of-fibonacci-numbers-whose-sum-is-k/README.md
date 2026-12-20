# 1414. 和为 K 的最少斐波那契数字数目

[力扣中国站原题](https://leetcode.cn/problems/find-the-minimum-number-of-fibonacci-numbers-whose-sum-is-k/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1401-1500.md)

从斐波那契数中选出尽量少的项，使和等于 k，允许重复选择。

## 贪心取不超过余数的最大斐波那契数

生成从一、二开始的不重复斐波那契序列，再按从大到小的次序，遇到不超过余量的项就取走。

## 为什么成立

相邻两项可合成下一项，重复的两项可改写成更高一项和更低一项，数量不会增加。持续整理可得到无相邻重复项的标准分解。更小的非相邻项之和达不到下一项，因此最大的可选项必需出现，递归处理余量即为最短方案。

## Python 3 实现

```python
class Solution:
    def findMinFibonacciNumbers(self, k):
        fib = [1, 2]
        while fib[-1] < k:
            fib.append(fib[-1] + fib[-2])
        count = 0
        for x in reversed(fib):
            if x <= k:
                k -= x
                count += 1
                if not k:
                    break
        return count
```

时间为 O(log k)，辅助空间为 O(log k)。

## 边界与验证

一在原序列中出现两次，只保留一个即可。若 k 本身是斐波那契数，只需一项。

本地通过 3 组公开输入和 82 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

贪心 · 数学

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
