# 338. 比特位计数

[力扣中国站原题](https://leetcode.cn/problems/counting-bits/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0301-0400.md)

[本题判题记录](https://leetcode.cn/problems/counting-bits/submissions/764040941/)已核对 15/15 个用例。运行时间 3 ms，击败 **99.17%**，内存 20.1 MB，击败 25.43%。 [查看同语言对比](../../官方判题.md)

计算从零到 n 的每个整数含有几个二进制一。

## 去掉最低位的一个一再递推

从一到 n 顺序计算。用 i 与 i−1 做按位与，得到少一个置位的数，读取它已有的计数再加一。

## 为什么成立

减一把最低的一个二进制一变成零，并把其右侧的零变成一。与原数做按位与后，只有原来最低的那个一被清掉。结果严格小于 i，所需答案一定已算好。

## Python 3 实现

```python
class Solution:
    def countBits(self, n):
        bits = [0] * (n + 1)
        for i in range(1, n + 1):
            bits[i] = bits[i & (i - 1)] + 1
        return bits
```

时间为 O(n)，辅助空间为 O(1)，不计输出。

## 边界与验证

从零个一的整数零开始，数组保留第零项。不调用任何内置位计数函数。

本地通过 2 组公开输入和 100 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

位运算 · 动态规划

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
