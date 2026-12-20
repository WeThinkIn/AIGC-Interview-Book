# 1304. 和为零的 N 个不同整数

[力扣中国站原题](https://leetcode.cn/problems/find-n-unique-integers-sum-up-to-zero/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1301-1400.md)

返回 n 个互不相同且总和为零的整数。

## 构造以零为中心的等差数列

从 1−n 开始，按步长二依次取值，最后一个数是 n−1。

## 为什么成立

首尾对称，每一对相反数都抵消。数列恰有 n 项，步长非零保证互不相同，奇数项时正中间是零。

## Python 3 实现

```python
class Solution:
    def sumZero(self, n):
        return list(range(1 - n, n, 2))
```

时间为 O(n)，辅助空间为 O(1) 不计输出。

## 边界与验证

n 等于一时结果是单独的零。range 的右边界不包含在输出内。

本地通过 3 组公开输入和 42 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 数学

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
