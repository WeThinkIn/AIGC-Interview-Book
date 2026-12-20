# 1963. 使字符串平衡的最小交换次数

[力扣中国站原题](https://leetcode.cn/problems/minimum-number-of-swaps-to-make-the-string-balanced/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1901-2000.md)

左右方括号数量相等，求任意交换两个位置使整串平衡的最少次数。

## 先消去合法括号对，再成对修复剩余失配

遇到左括号时增加待配对量，右括号尽量消耗已有左括号。最后剩下 k 个未配左括号，返回 k 除以二向上取整。

## 为什么成立

消去可配对部分后等价于 k 个右括号后接 k 个左括号，最大前缀亏欠为 k。一次交换至多改善两单位亏欠，从两端交换右、左括号可逐次修复两单位，奇数时最后再交换一对。

## Python 3 实现

```python
class Solution:
    def minSwaps(self, s):
        open_count = 0
        for c in s:
            if c == "[":
                open_count += 1
            elif open_count:
                open_count -= 1
        return (open_count + 1) // 2
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

已平衡时待配对量为零。这里允许任意两位置交换，无需累加相邻移动距离。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

栈 · 贪心 · 双指针 · 字符串

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
