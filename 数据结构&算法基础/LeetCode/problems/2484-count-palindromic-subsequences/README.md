# 2484. 统计回文子序列数目

[力扣中国站原题](https://leetcode.cn/problems/count-palindromic-subsequences/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2401-2500.md)

统计数字串中长度恰好为五的回文子序列，按下标选择次数计数。

## 滑动中心时只更新受影响的十种数字对

维护中心两侧的有序数字对数量，左侧按末位、首位作下标，右侧按首位、末位作下标。用一个变量保存对应计数相乘再求和的结果。中心右移时先从右侧删除当前数字参与的配对，累加答案后再加入左侧。

## 为什么成立

固定中心后，左边选出的两个字符必须与右边的两个字符互为倒序。两张表同一位置的计数乘积就是该字符组合的选择数。当前字符离开右侧或加入左侧，都只影响以它为内侧字符的那一行，增量更新能保持总配对数准确。

## Python 3 实现

```python
class Solution:
    def countPalindromes(self, s):
        left = [0] * 10
        right = [0] * 10
        pairs = [[0] * 10 for _ in range(10)]
        reverse = [[0] * 10 for _ in range(10)]
        for c in reversed(s):
            x = ord(c) - 48
            for y in range(10):
                reverse[x][y] += right[y]
            right[x] += 1
        total = matched = 0
        for c in s:
            x = ord(c) - 48
            right[x] -= 1
            row = reverse[x]
            col = pairs[x]
            for y in range(10):
                row[y] -= right[y]
                matched -= col[y] * right[y]
            total += matched
            for y in range(10):
                col[y] += left[y]
                matched += left[y] * row[y]
            left[x] += 1
        return total % 1000000007
```

时间为 O(10n)，辅助空间为 O(10²)。

## 边界与验证

必须先移出右侧、统计中心，再移入左侧，防止同一位置被选两次。所有字符相同时仍按不同下标组合计数。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

字符串 · 动态规划

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
