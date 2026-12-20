# 1190. 反转每对括号间的子串

[力扣中国站原题](https://leetcode.cn/problems/reverse-substrings-between-each-pair-of-parentheses/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1101-1200.md)

将括号内的字符串从内向外逐层反转，返回去掉所有括号后的结果。

## 先配对括号，再在匹配端跳转并反向读取

栈预处理每个括号的位置配对。从左向右开始读取，遇到括号就跳到匹配端并反向走一步，遇到字母则写入结果。

## 为什么成立

进入一层括号相当于反向遍历这一整段，退出该层时再次翻转方向。内层遵循同一规则，每个字母只按最终顺序输出一次。

## Python 3 实现

```python
class Solution:
    def reverseParentheses(self, s):
        pair = {}
        stack = []
        for i, c in enumerate(s):
            if c == "(":
                stack.append(i)
            elif c == ")":
                j = stack.pop()
                pair[i] = j
                pair[j] = i
        i = 0
        step = 1
        ans = []
        while 0 <= i < len(s):
            if s[i] in "()":
                i = pair[i]
                step = -step
            else:
                ans.append(s[i])
            i += step
        return "".join(ans)
```

时间为 O(n)，辅助空间为 O(n)。

## 边界与验证

空括号不会产生字符。使用跳转后的下一位置继续，避免在一对括号间原地往返。

本地通过 3 组公开输入和 70 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

栈 · 字符串 · 括号序列

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
