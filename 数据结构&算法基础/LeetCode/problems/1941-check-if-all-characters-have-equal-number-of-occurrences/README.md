# 1941. 检查是否所有字符出现次数相同

[力扣中国站原题](https://leetcode.cn/problems/check-if-all-characters-have-equal-number-of-occurrences/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1901-2000.md)

判断字符串中出现过的不同字符是否都出现了相同次数。

## 检查所有正频次是否只有一种取值

先将每个字符映射到其出现频次，再对频次集合去重，检查是否只剩一种。

## 为什么成立

字符串非空，每个出现的字符恰有一个正计数。所有计数相等当且仅当这些值构成的集合大小为一。

## Python 3 实现

```python
from collections import Counter


class Solution:
    def areOccurrencesEqual(self, s):
        return len(set(Counter(s).values())) == 1
```

时间为 O(n)，辅助空间为 O(Σ)，Σ 为字母种类数。

## 边界与验证

没有出现的字符不参与比较。仅有一种字符时结果也为真。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

哈希表 · 字符串 · 计数

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
