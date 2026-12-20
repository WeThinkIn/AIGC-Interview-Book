# 1417. 重新格式化字符串

[力扣中国站原题](https://leetcode.cn/problems/reformat-the-string/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1401-1500.md)

重排由小写字母与数字组成的字符串，使任意两个相邻字符属于不同类别。

## 把数量较多的一类放在偶数下标

将字母和数字分到两个数组中，数量多的一类填偶数位，另一类填奇数位。两类数量差超过一时返回空串。

## 为什么成立

交替排列中的两种类别最多相差一个位置。满足此条件时，偶数位置和奇数位置的数量恰好容纳两类字符，且相邻下标奇偶相反。

## Python 3 实现

```python
class Solution:
    def reformat(self, s):
        a = [c for c in s if c.isalpha()]
        b = [c for c in s if c.isdigit()]
        if len(a) < len(b):
            a, b = b, a
        if len(a) > len(b) + 1:
            return ""
        out = [""] * len(s)
        out[::2] = a
        out[1::2] = b
        return "".join(out)
```

时间为 O(n)，辅助空间为 O(n)。

## 边界与验证

等量时任何一类都可先放。只包含一个字符时原串本身合法。

本地通过 3 组公开输入和 65 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

字符串

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
