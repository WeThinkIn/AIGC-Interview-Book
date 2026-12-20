# 191. 位1的个数

[力扣中国站原题](https://leetcode.cn/problems/number-of-1-bits/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0101-0200.md)

[本题判题记录](https://leetcode.cn/problems/number-of-1-bits/submissions/764039481/)已核对 598/598 个用例。运行时间 0 ms，击败 **100.00%**，内存 19 MB，击败 87.68%。 [查看同语言对比](../../官方判题.md)

统计给定正整数的二进制表示中一的个数。

## 用整数置位计数读取二进制中的一

调用整数的 bit_count 方法，直接统计其二进制中置为一的位数。

## 为什么成立

无符号整数的各位与其二进制表示逐位对应，前导零既不改变值，也不影响置位数。

## Python 3 实现

```python
class Solution:
    def hammingWeight(self, n):
        return n.bit_count()
```

时间为 固定 32 位下 O(1)，辅助空间为 O(1)。

## 边界与验证

输入是整数。若不依赖内建位计数，也可反复清除最低位的一，直到数值为零。

本地通过 3 组公开输入和 70 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

位运算 · 分治

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
