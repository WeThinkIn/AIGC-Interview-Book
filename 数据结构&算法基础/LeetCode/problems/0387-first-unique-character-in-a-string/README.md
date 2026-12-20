# 387. 字符串中的第一个唯一字符

[力扣中国站原题](https://leetcode.cn/problems/first-unique-character-in-a-string/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0301-0400.md)

[本题判题记录](https://leetcode.cn/problems/first-unique-character-in-a-string/submissions/764047032/)已核对 107/107 个用例。运行时间 50 ms，击败 **80.41%**，内存 19.5 MB，击败 45.75%。 [查看同语言对比](../../官方判题.md)

返回第一个只出现一次的字符的下标，若不存在则返回 −1。

## 先统计次数再按原顺序找首项

第一遍记录每个字符在完整字符串中的出现次数，第二遍从左向右检索频数为一的字符。

## 为什么成立

完整频数能准确判断唯一性，按原下标递增首次命中就保证了位置最靠前。

## Python 3 实现

```python
from collections import Counter


class Solution:
    def firstUniqChar(self, s):
        freq = Counter(s)
        for i, c in enumerate(s):
            if freq[c] == 1:
                return i
        return -1
```

时间为 O(n)，辅助空间为 O(Σ)，Σ 为不同字母数。

## 边界与验证

第一次出现的字符仍可能在后文重复，必须先得到全串的频数。

本地通过 3 组公开输入和 75 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

队列 · 哈希表 · 字符串 · 计数

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
