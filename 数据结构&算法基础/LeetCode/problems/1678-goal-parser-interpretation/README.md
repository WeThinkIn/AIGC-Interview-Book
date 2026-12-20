# 1678. 设计 Goal 解析器

[力扣中国站原题](https://leetcode.cn/problems/goal-parser-interpretation/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1601-1700.md)

把命令中三个合法符号依次翻译成对应文本。

## 直接解码两个括号模式

原样保留 G，将空括号替换为 o，含 al 的括号替换为 al。

## 为什么成立

两种带括号的合法片段互不重叠，也不会通过第一次替换生成新的合法括号片段，因此分两轮替换和逐个解码等价。

## Python 3 实现

```python
class Solution:
    def interpret(self, command):
        return command.replace("()", "o").replace("(al)", "al")
```

时间为 O(n)，辅助空间为 O(n)。

## 边界与验证

相同命令连续多次出现时每个片段都要保留一次对应输出。

本地通过 3 组公开输入和 66 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

字符串

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
