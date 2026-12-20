# 1178. 猜字谜

[力扣中国站原题](https://leetcode.cn/problems/number-of-valid-words-for-each-puzzle/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1101-1200.md)

统计每个谜面能匹配多少单词，单词必须包含首字母且不得出现谜面外字符。

## 固定谜面首字母并枚举其余六位的子集

用位集合记录单词出现过的字母，按集合统计频次，超过七个不同字母的单词直接忽略。每个谜面首字母必选，其他六位任选。

## 为什么成立

每个合法单词的字母集合能且只能落入一个带首字母的子集。把这些集合的频次全部相加即可，重复字母不影响资格。

## Python 3 实现

```python
from collections import Counter


class Solution:
    def findNumOfValidWords(self, words, puzzles):
        def mask(s):
            v = 0
            for c in s:
                v |= 1 << (ord(c) - 97)
            return v

        freq = Counter()
        for w in words:
            v = mask(w)
            if v.bit_count() <= 7:
                freq[v] += 1
        ans = []
        for p in puzzles:
            first = mask(p[0])
            rest = mask(p[1:])
            sub = rest
            total = 0
            while True:
                total += freq.get(first | sub, 0)
                if not sub:
                    break
                sub = (sub - 1) & rest
            ans.append(total)
        return ans
```

时间为 期望 O(S+64q)，辅助空间为 O(u)，不含输出。

## 边界与验证

S 为词表字符数，q 为谜面数，u 为保留的集合数。空的可选子集也要检查，即单词只含首字母。

本地通过 2 组公开输入和 70 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

位运算 · 字典树 · 数组 · 哈希表

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
