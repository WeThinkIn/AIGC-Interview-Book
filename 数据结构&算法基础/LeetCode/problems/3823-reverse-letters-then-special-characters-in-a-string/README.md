# 3823. 反转一个字符串里的字母后反转特殊字符

[力扣中国站原题](https://leetcode.cn/problems/reverse-letters-then-special-characters-in-a-string/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/3801-3900.md)

分别反转字符串中小写字母和特殊字符的出现顺序，每个位置上的字符类型保持不变。

## 按字符类别分别入栈，再按原位置类别弹出

第一遍扫描把字母和其他字符分别存入两个列表。第二遍按原位置属于哪一类，从对应列表末尾弹出一个字符。

## 为什么成立

同类字符进入列表的顺序与原串一致，按后进先出取回就实现反转。每个位置仍从原来的类别取值，两种反转互不干扰。

## Python 3 实现

```python
class Solution:
    def reverseByType(self, s):
        letters = []
        others = []
        for c in s:
            (letters if c.isalpha() else others).append(c)
        return "".join(letters.pop() if c.isalpha() else others.pop() for c in s)
```

时间为 O(n)，辅助空间为 O(n)。

## 边界与验证

没有任何字母或没有特殊字符时，未使用的栈不会被访问。不能先把整个字符串反转，那会移动类别所在位置。

本地通过 3 组公开输入和 85 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

双指针 · 字符串 · 模拟

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
