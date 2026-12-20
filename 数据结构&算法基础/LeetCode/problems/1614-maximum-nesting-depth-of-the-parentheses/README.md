# 1614. 括号的最大嵌套深度

[力扣中国站原题](https://leetcode.cn/problems/maximum-nesting-depth-of-the-parentheses/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1601-1700.md)

返回合法括号表达式的最大嵌套层数。

## 统计同时未闭合的左括号数

左括号使当前嵌套深度加一，右括号使它减一，其他字符不影响深度。

## 为什么成立

任意前缀结束时，尚未匹配的左括号数恰好等于当前所在层数。深度只在读入左括号时增加，在这些时刻维护最大值即可。

## Python 3 实现

```python
class Solution:
    def maxDepth(self, s):
        depth = best = 0
        for c in s:
            if c == "(":
                depth += 1
                if depth > best:
                    best = depth
            elif c == ")":
                depth -= 1
        return best
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

没有括号时结果为零。题目保证表达式合法，无需另外处理多余右括号。

本地通过 3 组公开输入和 66 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

栈 · 字符串 · 括号序列

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
