# 1881. 插入后的最大值

[力扣中国站原题](https://leetcode.cn/problems/maximum-value-after-insertion/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1801-1900.md)

把一个数字插入整数的十进制表示中，使插入后得到的整数最大。

## 按正负号选择首个能改善高位的位置

正数遇到首个小于新数字的位置就在它之前插入。负数要使绝对值更小，遇到首个更大的数字时插入。若都没遇到就追加到末尾。

## 为什么成立

所有候选的位数和正负号相同，最先出现差异的高位决定大小。在第一次严格改善前插入只可能更差或持平，错过这次改善则必然更差。

## Python 3 实现

```python
class Solution:
    def maxValue(self, n, x):
        digit = str(x)
        negative = n[0] == "-"
        for i in range(int(negative), len(n)):
            if n[i] > digit if negative else n[i] < digit:
                return n[:i] + digit + n[i:]
        return n + digit
```

时间为 O(n)，辅助空间为 O(n)，含字符串拼接。

## 边界与验证

负号不能作为数位参与比较。经过相同数字时继续向后扫描。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

贪心 · 字符串

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
