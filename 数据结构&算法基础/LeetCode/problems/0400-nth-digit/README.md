# 400. 第 N 位数字

[力扣中国站原题](https://leetcode.cn/problems/nth-digit/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0301-0400.md)

[本题判题记录](https://leetcode.cn/problems/nth-digit/submissions/764047745/)已核对 72/72 个用例。运行时间 0 ms，击败 **100.00%**，内存 19.1 MB，击败 40.91%。 [查看同语言对比](../../官方判题.md)

将正整数按顺序拼成数字串，查找指定位置的数字。

## 跳过等位数整数构成的连续区段

先把从一计数的位置换成从零计数的偏移。d 位正整数共有 9×10 的 d−1 次幂个。依次扣除整段的数字长度，剩余偏移除以 d 就能确定具体整数和它内部的位置。

## 为什么成立

等位数区段中每个整数都恰好占 d 个字符，商给出应跳过的整数数量，余数给出从左起的位次。最后用十的幂和整除提取该位。

## Python 3 实现

```python
class Solution:
    def findNthDigit(self, k):
        if k == 0:
            return 0
        width, base = 1, 1
        k -= 1
        while k >= 9 * width * base:
            k -= 9 * width * base
            base *= 10
            width += 1
        offset, digit = divmod(k, width)
        return (base + offset) // (10 ** (width - 1 - digit)) % 10
```

时间为 O(log n)，辅助空间为 O(1)。

## 边界与验证

题目从一开始计数。第九位是九，第十位是十的十位，第十一位为零，要分清数字串位置和整数内部位次。

本地通过 2 组公开输入和 81 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

数学 · 二分查找

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
