# 3435. 最短公共超序列的字母出现频率

[力扣中国站原题](https://leetcode.cn/problems/frequencies-of-shortest-supersequences/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/3401-3500.md)

给定一批双字母词，求所有最短公共超序列所对应的不同字母频数表。

## 找出可以只出现一次的最大无环字母集合

每个词 xy 表示 x 需要先于 y。选择一组只出现一次的字母，它们之间的先后约束必须无环。用位集合枚举并逐个移去无入边的点，找出所有最大可行集合。

## 为什么成立

对其余字母各放两份，一份在最前、一份在最后。中间把单次字母按拓扑序排列，就满足所有二字母约束。出现超过两次不会更短，因此最大化单次字母数量恰好最优。

## Python 3 实现

```python
class Solution:
    def supersequences(self, words):
        chars = sorted(set("".join(words)))
        pos = {c: i for i, c in enumerate(chars)}
        n = len(chars)
        pred = [0] * n
        for a, b in words:
            pred[pos[b]] |= 1 << pos[a]
        valid = bytearray(1 << n)
        valid[0] = 1
        best = 0
        sets = [0]
        for mask in range(1, 1 << n):
            rest = mask
            while rest:
                bit = rest & -rest
                rest -= bit
                if not pred[bit.bit_length() - 1] & mask:
                    valid[mask] = valid[mask ^ bit]
                    break
            if valid[mask]:
                size = mask.bit_count()
                if size > best:
                    best, sets = size, [mask]
                elif size == best:
                    sets.append(mask)
        answer = []
        for mask in sets:
            counts = [0] * 26
            for i, c in enumerate(chars):
                counts[ord(c) - 97] = 1 if mask >> i & 1 else 2
            answer.append(counts)
        return answer
```

时间为 O(σ·2^σ+26A)，辅助空间为 O(2^σ) 不计结果。

## 边界与验证

包含两个相同字母的词相当于自环，该字母不能只出现一次。σ 至多十六，A 为返回的不同频数表数量。

本地通过 3 组公开输入和 40 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

位运算 · 图 · 拓扑排序 · 数组

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
