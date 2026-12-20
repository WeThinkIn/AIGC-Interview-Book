# 2129. 将标题首字母大写

[力扣中国站原题](https://leetcode.cn/problems/capitalize-the-title/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2101-2200.md)

把标题中的短词全部变成小写，较长单词仅保留首字母大写。

## 按词长选择大小写规则

按空格拆成单词，长度不超过二时整体转小写，其余使用首字母大写且后续小写的转换，再用空格连接。

## 为什么成立

单词之间没有相互依赖，每个单词按自身长度唯一决定变换规则，原来的次序保持不变。

## Python 3 实现

```python
class Solution:
    def capitalizeTitle(self, title):
        return " ".join(
            w.lower() if len(w) < 3 else w.capitalize() for w in title.split()
        )
```

时间为 O(n)，辅助空间为 O(n)。

## 边界与验证

长度恰好为三时要大写首字母。输入单词之间只有一个空格。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

字符串

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
