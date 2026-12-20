# 921. 使括号有效的最少添加

[力扣中国站原题](https://leetcode.cn/problems/minimum-add-to-make-parentheses-valid/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0901-1000.md)

求把括号串变为有效括号序列至少需要插入的括号数。

## 先补前缀缺少的左括号

统计未匹配的左括号。右括号优先与左侧已有括号配对，没有可用左括号就记录一次补入。

## 为什么成立

右括号出现时若前面没有可配对的括号，以后补入的右侧字符无法修复当前前缀，必须补左括号。剩余的左括号各补一个右括号即可。

## Python 3 实现

```python
class Solution:
    def minAddToMakeValid(self, s):
        opens = missing = 0
        for c in s:
            if c == "(":
                opens += 1
            elif opens:
                opens -= 1
            else:
                missing += 1
        return missing + opens
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

全部同向时每个字符都需要配对。左右数量相等也可能因顺序不合法而需要插入。

本地通过 2 组公开输入和 75 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

栈 · 贪心 · 字符串 · 括号序列

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
