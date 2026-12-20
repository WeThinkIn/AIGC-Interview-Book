# 66. 加一

[力扣中国站原题](https://leetcode.cn/problems/plus-one/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0001-0100.md)

[本题判题记录](https://leetcode.cn/problems/plus-one/submissions/764035171/)已核对 115/115 个用例。运行时间 0 ms，击败 **100.00%**，内存 19.1 MB，击败 44.12%。 [查看同语言对比](../../官方判题.md)

用十进制数字数组表示一个整数，求它加 1 后的数组。

## 只处理末尾连续的 9

从末位开始。遇到 9 就置零并继续进位，遇到小于 9 的数字就将它加一并立即返回。

## 为什么成立

加一时低位向高位传播的进位只能是 1。第一个非 9 数位会吸收该进位，因此更高位保持原状。

## Python 3 实现

```python
class Solution:
    def plusOne(self, digits: list[int]) -> list[int]:
        for i in range(len(digits) - 1, -1, -1):
            if digits[i] < 9:
                digits[i] += 1
                return digits
            digits[i] = 0
        return [1] + digits
```

时间为 最坏 O(n)，辅助空间为 O(1)，不含返回值。

## 边界与验证

所有数位都为 9 时需要补一个最高位 1。本实现会修改传入的数字数组。

本地通过 4 组公开输入和 100 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

数组 · 数学

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
