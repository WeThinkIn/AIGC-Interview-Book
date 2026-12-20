# 2429. 最小异或

[力扣中国站原题](https://leetcode.cn/problems/minimize-xor/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2401-2500.md)

构造与第二个数置位数量相同的正整数，使它和第一个数的异或值最小。

## 只改动满足置位数量所必需的最低位

以第一个数为候选。若一太多，就用与前一整数按位与的方法逐次清掉最低的一。若一太少，就与后一整数按位或，逐次补上最低的零。

## 为什么成立

异或值在不同的位上为一，改变高位的代价大于全部更低位之和。调整置位数量只需向同一方向修改指定数目的位，选择能修改的最低位集合最优。

## Python 3 实现

```python
class Solution:
    def minimizeXor(self, num1, num2):
        delta = num2.bit_count() - num1.bit_count()
        x = num1
        while delta < 0:
            x &= x - 1
            delta += 1
        while delta > 0:
            x |= x + 1
            delta -= 1
        return x
```

时间为 O(B)，B 为数值位数，辅助空间为 O(1)。

## 边界与验证

两数的置位数量相同就直接返回第一个数。缺少的位可以补到原二进制表示的最高位之外。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

贪心 · 位运算

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
