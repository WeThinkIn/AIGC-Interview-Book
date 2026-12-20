# 792. 匹配子序列的单词数

[力扣中国站原题](https://leetcode.cn/problems/number-of-matching-subsequences/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0701-0800.md)

统计多少个给定单词是原串的子序列，重复单词分别计数。

## 按等待的下一个字符分桶

每个不同单词保存一个迭代器，按下一次希望遇到的字符分组。扫描原串时仅推进当前字符对应的那一组，完成的单词一次加上全部频次。

## 为什么成立

每个字符总在可用的最早位置匹配，这样保留最多的剩余原串。一个单词若能成为子序列，贪心推进最终必能读完。

## Python 3 实现

```python
from collections import defaultdict, Counter


class Solution:
    def numMatchingSubseq(self, s, words):
        waiting = defaultdict(list)
        for word, count in Counter(words).items():
            it = iter(word)
            waiting[next(it)].append((it, count))
        answer = 0
        for c in s:
            for it, count in waiting.pop(c, ()):
                after = next(it, None)
                if after is None:
                    answer += count
                else:
                    waiting[after].append((it, count))
        return answer
```

时间为 O(n+L) 期望，L 为单词总长度，辅助空间为 O(d)，d 为不同单词数。

## 边界与验证

必须先取走整个旧桶再推进迭代器，否则重复字符可能在同一个原串位置连续匹配两次。

本地通过 2 组公开输入和 45 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

字典树 · 数组 · 哈希表 · 字符串

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
