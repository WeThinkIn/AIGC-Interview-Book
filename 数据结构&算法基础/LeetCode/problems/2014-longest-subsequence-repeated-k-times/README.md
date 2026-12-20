# 2014. 重复 K 次的最长子序列

[力扣中国站原题](https://leetcode.cn/problems/longest-subsequence-repeated-k-times/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2001-2100.md)

找出重复 k 次后仍是原串子序列的最长字符串，等长时选字典序最大的。

## 按长度和字典序扩展能重复 k 次的子序列

每个字符最多使用其出现次数整除 k 次。逐层扩展候选，按字典序从大到小追加还能使用的字符，用顺序扫描验证重复后能否匹配。

## 为什么成立

若完整候选重复 k 次后可匹配，删除每段末尾相同长度的部分后，其任意前缀重复 k 次也可匹配，所以剪掉失败的前缀不会漏解。每层降序排列，最后一层首项最优。

## Python 3 实现

```python
from collections import Counter


class Solution:
    def longestSubsequenceRepeatedK(self, s, k):
        quota = {c: v // k for c, v in Counter(s).items() if v >= k}
        chars = sorted(quota, reverse=True)

        def feasible(seq):
            it = iter(s)
            return all(c in it for c in seq * k)

        level = [""]
        while True:
            nxt = []
            for p in level:
                for c in chars:
                    if p.count(c) < quota[c] and feasible(p + c):
                        nxt.append(p + c)
            if not nxt:
                return level[0]
            level = nxt
```

时间为 O(Pn)，P 为尝试的候选数，答案长度小于八，辅助空间为 O(P·⌊n/k⌋+n)。

## 边界与验证

题设 n 小于 8k，因此所有字符配额相加不超过七。没有非空候选时返回初始空串。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

哈希表 · 双指针 · 字符串 · 回溯

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
