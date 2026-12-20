# 2299. 强密码检验器 II

[力扣中国站原题](https://leetcode.cn/problems/strong-password-checker-ii/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2201-2300.md)

按题面给定的长度、大小写、数字、特殊字符和相邻不重复要求判断一个字符串是否合格。

## 用四位掩码检查字符类别并比较相邻字符

先检查最短长度，再逐字符与前一个字符比较，并在掩码中标记已出现的字符类型。结束时检查四类是否集齐。

## 为什么成立

相邻比较逐一覆盖所有相邻对，按位或保留所有曾出现过的类别。因此没有提前失败且掩码四位都置一时，所有规定条件同时满足。

## Python 3 实现

```python
class Solution:
    def strongPasswordCheckerII(self, password):
        if len(password) < 8:
            return False
        mask = 0
        prev = ""
        for ch in password:
            if ch == prev:
                return False
            prev = ch
            if ch.islower():
                mask |= 1
            elif ch.isupper():
                mask |= 2
            elif ch.isdigit():
                mask |= 4
            elif ch in "!@#$%^&*()-+":
                mask |= 8
        return mask == 15
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

相同字符间隔出现是允许的。特殊字符按题目列出的集合判断。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

字符串

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
