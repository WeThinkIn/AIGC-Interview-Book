# 258. 各位相加

[力扣中国站原题](https://leetcode.cn/problems/add-digits/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0201-0300.md)

[本题判题记录](https://leetcode.cn/problems/add-digits/submissions/764043235/)已核对 1101/1101 个用例。运行时间 0 ms，击败 **100.00%**，内存 19.1 MB，击败 44.10%。 [查看同语言对比](../../官方判题.md)

反复把十进制各位求和直到只剩一位，返回最终结果。

## 用模九同余求数根

正整数直接映射到 1 至 9 中与原数模九同余的那个值，零单独处理。

## 为什么成立

十的每个非负整数次幂模九都余一，按位求和保持模九余数。正整数的位和仍为正，终止时只能落在 1 至 9 中。

## Python 3 实现

```python
class Solution:
    def addDigits(self, num):
        return 0 if num == 0 else 1 + (num - 1) % 9
```

时间为 O(1)，辅助空间为 O(1)。

## 边界与验证

正的九的倍数最终得到 9，不能直接返回模九余数。

本地通过 2 组公开输入和 100 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

数学 · 数论 · 模拟

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
