# 916. 单词子集

[力扣中国站原题](https://leetcode.cn/problems/word-subsets/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0901-1000.md)

找出第一组中能分别包含第二组每个单词全部字符的单词，重复字符也要满足数量。

## 合并所有单词对每个字符的需求上限

按字母取第二组各单词需求次数的最大值，先核对需求较大的字母。u 是需求字母数。

## 为什么成立

包含所有单词意味着每个字母都要满足它的最大需求。满足这些最大值后，每一个单词的逐字母需求都已覆盖。

## Python 3 实现

```python
from collections import Counter


class Solution:
    def wordSubsets(self, words1, words2):
        need = Counter()
        for w in words2:
            for c, k in Counter(w).items():
                if k > need[c]:
                    need[c] = k
        if sum(need.values()) > 10:
            return []
        items = sorted(need.items(), key=lambda p: -p[1])
        return [w for w in words1 if all(w.count(c) >= k for c, k in items)]
```

时间为 O(S₂+uS₁)，S 为两组字符总数，辅助空间为 O(Σ)，Σ 为字母表大小。

## 边界与验证

第二组的需求不相加。单词最长十个字符，总需求超过十时可直接排除全部候选。

本地通过 3 组公开输入和 75 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 哈希表 · 字符串

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
