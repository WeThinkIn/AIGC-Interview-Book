# 481. 神奇字符串

[力扣中国站原题](https://leetcode.cn/problems/magical-string/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0401-0500.md)

[本题判题记录](https://leetcode.cn/problems/magical-string/submissions/764051774/)已核对 64/64 个用例。运行时间 29 ms，击败 **100.00%**，内存 19.2 MB，击败 84.18%。 [查看同语言对比](../../官方判题.md)

一个只含一和二的序列，其连续段长度依次等于序列自身，求前 n 项中一的数量。

## 双指针逐段生成自描述序列

固定最初三个数字 1、2、2。从第三个数字开始读下一段长度，在尾部追加交替的数字一或二。

## 为什么成立

已有前缀给出了下一段的长度，连续段的值在一和二之间交替，因此后续内容唯一确定。每次读一个长度至少追加一项，读指针不会越界。

## Python 3 实现

```python
class Solution:
    def magicalString(self, n):
        if n <= 3:
            return 1
        seq = bytearray([1, 2, 2])
        i = 2
        value = 1
        while len(seq) < n:
            seq.append(value)
            if seq[i] == 2:
                seq.append(value)
            value = 3 - value
            i += 1
        return seq.count(1, 0, n)
```

时间为 O(n)，辅助空间为 O(n)。

## 边界与验证

最后一次可能多追加一项，统计时只考虑前 n 项。

本地通过 2 组公开输入和 65 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

双指针 · 字符串

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
