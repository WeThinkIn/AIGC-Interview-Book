# 2423. 删除字符使频率相同

[力扣中国站原题](https://leetcode.cn/problems/remove-letter-to-equalize-frequency/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2401-2500.md)

必须删掉恰好一个字符，判断能否使剩余每一种字母的出现次数相同。

## 按字母出现频率再次分组

先统计字母频率，再统计各个频率对应的字母数量。若有两档，只需检查能否删光唯一的单次字母，或让唯一较高频的字母下降到较低档。

## 为什么成立

一次删除最多影响一个字母。若它删除后消失，原先必须只有一个多余的单次字母。若它仍保留，就必须恰好是唯一多出一次的字母。超过两档的频率不能靠一次删除统一。

## Python 3 实现

```python
from collections import Counter


class Solution:
    def equalFrequency(self, word):
        freq = Counter(word)
        groups = Counter(freq.values())
        if len(groups) == 1:
            return len(freq) == 1 or 1 in groups
        if len(groups) != 2:
            return False
        a, b = sorted(groups)
        return (a == 1 and groups[a] == 1) or (b == a + 1 and groups[b] == 1)
```

时间为 O(n)，辅助空间为 O(Σ)，Σ 为字母种数。

## 边界与验证

原有频率完全一致时，仅当只有一种字母或所有字母都仅出现一次才可行，不能省略这次删除。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

哈希表 · 字符串 · 计数

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
