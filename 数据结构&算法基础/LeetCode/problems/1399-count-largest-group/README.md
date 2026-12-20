# 1399. 统计最大组的数目

[力扣中国站原题](https://leetcode.cn/problems/count-largest-group/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1301-1400.md)

按十进制数位和划分从一到 n 的整数，统计大小并列最大的组数。

## 复用去掉个位后的数位和

从小到大计算每个整数的数位和，以它为下标累计组大小，最后数有多少组达到了峰值。

## 为什么成立

去掉个位得到的整数一定更小，已知其数位和后加上个位正好得到当前组号。每个数只进入对应的一组。

## Python 3 实现

```python
class Solution:
    def countLargestGroup(self, n):
        digits = [0] * (n + 1)
        freq = [0] * (9 * len(str(n)) + 1)
        for i in range(1, n + 1):
            digits[i] = digits[i // 10] + i % 10
            freq[digits[i]] += 1
        return freq.count(max(freq))
```

时间为 O(n)，辅助空间为 O(n)。

## 边界与验证

一位数自身就是组号。n 为正，空桶不可能和最大组并列。

本地通过 2 组公开输入和 84 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

哈希表 · 数学 · 计数

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
