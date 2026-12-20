# 1807. 替换字符串中的括号内容

[力扣中国站原题](https://leetcode.cn/problems/evaluate-the-bracket-pairs-of-a-string/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1801-1900.md)

将每对括号及其中的键替换为词表中的值，缺失键替换成问号。

## 按括号边界切片并查询键值表

左括号出现时先保留它之前的普通文本。遇到右括号时用两括号之间的键查表，继续从右括号后一位收集文本。

## 为什么成立

括号配对且不会嵌套，扫描时每个片段的类型由下一个括号唯一确定。每段依次产生原文或一次替换，按顺序连接正是所需结果。

## Python 3 实现

```python
class Solution:
    def evaluate(self, s, knowledge):
        values = dict(knowledge)
        out = []
        start = 0
        for i, x in enumerate(s):
            if x == "(":
                out.append(s[start:i])
                start = i + 1
            elif x == ")":
                out.append(values.get(s[start:i], "?"))
                start = i + 1
        out.append(s[start:])
        return "".join(out)
```

时间为 O(n+L+R) 期望，L 为词表总长，R 为输出长度，辅助空间为 O(L+n+R)。

## 边界与验证

相邻括号间允许空文本。最后一个右括号之后的尾串也要保留。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 哈希表 · 字符串

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
