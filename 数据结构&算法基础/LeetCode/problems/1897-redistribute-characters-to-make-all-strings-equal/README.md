# 1897. 重新分配字符使所有字符串都相等

[力扣中国站原题](https://leetcode.cn/problems/redistribute-characters-to-make-all-strings-equal/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1801-1900.md)

允许把任意字符移到另一个串的任意位置，判断能否将全部字符串变得相同。

## 逐个检查字符总数能否均分

汇总所有字符频次，检查每个频次是否能整除字符串数量。

## 为什么成立

最终各串完全相同，每个字母总数都必须是串数的倍数。反过来，若可以均分，按同一顺序给每个串分配相同数量的每种字符即可构造相同结果。

## Python 3 实现

```python
from collections import Counter


class Solution:
    def makeEqual(self, words):
        n = len(words)
        freq = Counter(c for w in words for c in w)
        return all(v % n == 0 for v in freq.values())
```

时间为 O(L)，L 为所有字符串总长度，辅助空间为 O(Σ)，Σ 为字符集大小。

## 边界与验证

只有一个串时天然满足要求。原来的长度可以不同。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

哈希表 · 字符串 · 计数

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
