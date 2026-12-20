# LCR 133. 位 1 的个数

[力扣中国站原题](https://leetcode.cn/problems/er-jin-zhi-zhong-1de-ge-shu-lcof/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/LCR.md)

统计一个无符号三十二位整数的二进制表示中有多少个一。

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

题面样例以三十二位二进制文本展示，调用解法时传入已经解析好的非负整数。

本地通过 3 组公开输入和 70 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

位运算

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
