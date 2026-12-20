# 1249. 移除无效的括号

[力扣中国站原题](https://leetcode.cn/problems/minimum-remove-to-make-valid-parentheses/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1201-1300.md)

删除最少的括号使剩下的字符串括号匹配，保留所有字母的次序。

## 用栈记录没有配对的左括号

扫描时保存左括号位置，遇到右括号就尽量匹配最近的左括号。无左括号可用时删除当前右括号，最后删除栈中多余的左括号。

## 为什么成立

一个前缀中多出的右括号无法通过后来的字符修复，必须删去相应数量。其余右括号都已配对，栈内恰是最少要删去的剩余左括号。

## Python 3 实现

```python
class Solution:
    def minRemoveToMakeValid(self, s):
        a = list(s)
        opens = []
        for i, c in enumerate(a):
            if c == "(":
                opens.append(i)
            elif c == ")":
                if opens:
                    opens.pop()
                else:
                    a[i] = ""
        for i in opens:
            a[i] = ""
        return "".join(a)
```

时间为 O(n)，辅助空间为 O(n)。

## 边界与验证

答案可不唯一。使用空串标记删除位置，不移动下标，最后一次性拼接。

本地通过 3 组公开输入和 68 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

栈 · 字符串

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
