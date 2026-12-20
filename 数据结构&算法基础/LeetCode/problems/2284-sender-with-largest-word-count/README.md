# 2284. 最多单词数的发件人

[力扣中国站原题](https://leetcode.cn/problems/sender-with-largest-word-count/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2201-2300.md)

求发送单词总数最多的发件人，并列时选字典序最大的姓名。

## 按发件人累计单词数并比较二元排序键

统计每条消息中的空格数加一，按发件人累加。以累计单词数和姓名组成排序键取最大者。

## 为什么成立

单词之间只有一个空格且首尾无空格，单词数恰为空格数加一。二元键先比较总数，相同才比较姓名，正好符合选取规则。

## Python 3 实现

```python
from collections import Counter


class Solution:
    def largestWordCount(self, messages, senders):
        totals = Counter()
        for text, name in zip(messages, senders):
            totals[name] += text.count(" ") + 1
        return max(totals, key=lambda name: (totals[name], name))
```

时间为 O(L)，L 为消息和姓名的总长度，辅助空间为 O(d)，d 为发件人个数。

## 边界与验证

同一人可发多条消息，姓名比较区分大小写。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 哈希表 · 字符串 · 计数

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
