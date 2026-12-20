# 717. 1 比特与 2 比特字符

[力扣中国站原题](https://leetcode.cn/problems/1-bit-and-2-bit-characters/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0701-0800.md)

[本题判题记录](https://leetcode.cn/problems/1-bit-and-2-bit-characters/submissions/764154829/)已核对 95/95 个用例。运行时间 0 ms，击败 **100.00%**，内存 18.9 MB，击败 100.00%。 [查看同语言对比](../../官方判题.md)

已知编码最后一位是零，判断最后一个字符能否确定为单比特。

## 检查末尾零前连续一的奇偶性

从倒数第二位向左找连续的一，计算这段的长度是奇数还是偶数。

## 为什么成立

每个零都会结束一个字符，所以这段连续一一定从字符边界开始。每两个一组成一个双比特字符，多出来的一个一就会占用结尾零。

## Python 3 实现

```python
class Solution:
    def isOneBitCharacter(self, bits):
        i = len(bits) - 2
        while i >= 0 and bits[i]:
            i -= 1
        return (len(bits) - 2 - i) % 2 == 0
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

数组只有末尾零时连续一的个数为零，末字符正是单独的零。

本地通过 2 组公开输入和 45 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

数组

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
