# 461. 汉明距离

[力扣中国站原题](https://leetcode.cn/problems/hamming-distance/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0401-0500.md)

[本题判题记录](https://leetcode.cn/problems/hamming-distance/submissions/764050714/)已核对 149/149 个用例。运行时间 0 ms，击败 **100.00%**，内存 19.1 MB，击败 51.07%。 [查看同语言对比](../../官方判题.md)

计算两个非负整数二进制表示中不同位的数量。

## 计算异或结果的置位数

对两个数做异或，统计结果中的二进制 1。

## 为什么成立

异或在相同位上产生零，在不同位上产生一。每个不同位置都被准确计数一次。

## Python 3 实现

```python
class Solution:
    def hammingDistance(self, x, y):
        return (x ^ y).bit_count()
```

时间为 O(1)，按题设定宽整数计，辅助空间为 O(1)。

## 边界与验证

无需显式给较短二进制串补零，整数异或已经按位权对齐。

本地通过 2 组公开输入和 65 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

位运算

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
