# 30. 串联所有单词的子串

[力扣中国站原题](https://leetcode.cn/problems/substring-with-concatenation-of-all-words/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0001-0100.md)

[本题判题记录](https://leetcode.cn/problems/substring-with-concatenation-of-all-words/submissions/764033741/)已核对 183/183 个用例。运行时间 22 ms，击败 **96.21%**，内存 19.9 MB，击败 11.68%。 [查看同语言对比](../../官方判题.md)

在文本中找出所有由给定等长单词恰好各用指定次数拼成的子串起点。

## 按单词长度分组滑动

把起点按除以单词长度 w 的余数分组。每组以 w 为步长读取一个词。词不在字典中就清空窗口，某个词超量时就从左侧移除单词直到恢复合法。

## 为什么成立

窗口里每个词的出现次数都不超过目标。窗口含有 k 个单词时，次数总和等于所需总数，所有词的计数便都恰好相等。n 为文本长度，d 为不同词数。每个切片需复制 w 个字符。

## Python 3 实现

```python
from collections import Counter


class Solution:
    def findSubstring(self, s: str, words: list[str]) -> list[int]:
        size, width = len(words), len(words[0])
        limit = len(s) - size * width
        if limit < 0:
            return []
        target = Counter(words)
        result = []
        for base in range(min(width, limit + 1)):
            used = {}
            left = base
            for pos in range(base, len(s) - width + 1, width):
                word = s[pos : pos + width]
                if word not in target:
                    used.clear()
                    left = pos + width
                    continue
                used[word] = used.get(word, 0) + 1
                while used[word] > target[word]:
                    front = s[left : left + width]
                    used[front] -= 1
                    left += width
                if pos + width - left == size * width:
                    result.append(left)
        return result
```

时间为 期望 O((n+k)w)，辅助空间为 O(dw)，不含输出。

## 边界与验证

同一个词可以出现多次。例如文本 aaaaaa 与两个 aa 的合法起点为 0、1、2，只检查对齐到 0 的位置会漏解。

本地通过 3 组公开输入和 100 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

哈希表 · 字符串 · 滑动窗口

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
