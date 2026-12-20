# 179. 最大数

[力扣中国站原题](https://leetcode.cn/problems/largest-number/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0101-0200.md)

[本题判题记录](https://leetcode.cn/problems/largest-number/submissions/764039218/)已核对 237/237 个用例。运行时间 2 ms，击败 **84.18%**，内存 18.9 MB，击败 99.87%。 [查看同语言对比](../../官方判题.md)

将给定的非负整数重排，拼接得到最大的十进制字符串。

## 比较两种拼接顺序

对相邻两串 a 和 b，若 ab 大于 ba，就让 a 在前。按这条规则降序拼接。

## 为什么成立

把 a、b 对应的整数记为 A、B，位数记为 p、q。比较 ab 与 ba 等价于比较 A/(10ᵖ−1) 与 B/(10ᑫ−1)，所以次序可传递。交换相邻逆序对会让拼接结果变大，排序后便达到最大值。

## Python 3 实现

```python
from functools import cmp_to_key


class Solution:
    def largestNumber(self, nums):
        def order(a, b):
            ab, ba = a + b, b + a
            return (ab < ba) - (ab > ba)

        parts = sorted(map(str, nums), key=cmp_to_key(order))
        return "0" if parts[0] == "0" else "".join(parts)
```

时间为 O(n log n · L)，L 为最长数字串长度，辅助空间为 O(nL)。

## 边界与验证

最大的一段为零说明所有项都为零，此时只输出一个零。

本地通过 2 组公开输入和 102 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

贪心 · 数组 · 字符串 · 排序

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
