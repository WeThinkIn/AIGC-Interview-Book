# 1903. 字符串中的最大奇数

[力扣中国站原题](https://leetcode.cn/problems/largest-odd-number-in-string/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1901-2000.md)

从数字串中选一个连续片段，使其表示的奇数最大。

## 截至最右侧奇数位保留最长前缀

从右向左找到第一个奇数数字，返回从原串开头到这一位的整个前缀。

## 为什么成立

奇数的末位必须为奇数，因而最右侧奇数位决定最晚的结束位置。从原串首位开始能得到最长且没有前导零的合法数字，必然最大。

## Python 3 实现

```python
class Solution:
    def largestOddNumber(self, num):
        for i in range(len(num) - 1, -1, -1):
            if num[i] in "13579":
                return num[: i + 1]
        return ""
```

时间为 O(n)，辅助空间为 O(1)，不计输出。

## 边界与验证

所有数字均为偶数时返回空串。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

贪心 · 数学 · 字符串

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
