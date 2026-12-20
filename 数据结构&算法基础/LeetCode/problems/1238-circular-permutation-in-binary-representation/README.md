# 1238. 循环码排列

[力扣中国站原题](https://leetcode.cn/problems/circular-permutation-in-binary-representation/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1201-1300.md)

构造从指定起点开始的 n 位整数循环排列，要求任意相邻两数及首尾只差一位。

## 对反射格雷码整体异或起点

按自然数顺序取 i 与右移一位的 i 的异或值，再把每个结果与指定起点做异或。

## 为什么成立

二进制加一会翻转末尾连续的一和它前面的零，右移异或后只有最高变化位保留。首尾格雷码也只差最高位，统一异或不改变差异位置。映射可从高位逐位逆推，故无重复。

## Python 3 实现

```python
class Solution:
    def circularPermutation(self, n, start):
        return [start ^ i ^ (i >> 1) for i in range(1 << n)]
```

时间为 O(2ⁿ)，辅助空间为 O(1)，不含输出。

## 边界与验证

第一个格雷码为零，平移之后就是给定起点。n 为一时两个数同样满足要求。

本地通过 2 组公开输入和 68 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

位运算 · 数学 · 回溯

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
