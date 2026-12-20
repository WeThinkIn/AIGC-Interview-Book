# 1864. 构成交替字符串需要的最小交换次数

[力扣中国站原题](https://leetcode.cn/problems/minimum-number-of-swaps-to-make-the-binary-string-alternating/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1801-1900.md)

每次可以互换任意两个位置，求将二进制串变为交替串的最少次数。

## 按奇偶位置统计需要互换的一和零

先比较零和一的数量，差超过一就无解。若一更多，所有一应在偶数位，反之应在奇数位。数量相等时比较两种布局。

## 为什么成立

交换不改变字符总数。选定可行布局后，放错位置的一与放错位置的零数量相等，一次交换正好能纠正一对，因此错位的一的个数就是最少次数。

## Python 3 实现

```python
class Solution:
    def minSwaps(self, s):
        ones = s.count("1")
        zeros = len(s) - ones
        if abs(ones - zeros) > 1:
            return -1
        first = s[::2].count("1")
        if ones > zeros:
            return ones - first
        if ones < zeros:
            return first
        return min(first, ones - first)
```

时间为 O(n)，辅助空间为 O(n)，使用偶数位切片。

## 边界与验证

奇数长度时首字符必须是较多的字符。已经交替时返回零。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

贪心 · 字符串

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
