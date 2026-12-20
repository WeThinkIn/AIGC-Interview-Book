# 2157. 字符串分组

[力扣中国站原题](https://leetcode.cn/problems/groups-of-strings/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2101-2200.md)

若两个词的字母集合可通过添加、删除或替换一个字母互相变换，就把它们连在一起，求连通组数与最大组大小。

## 完整掩码和删一位掩码共用并查集

每个词登记完整掩码以及删除任一字母得到的所有掩码。对同一掩码只保留首位登记者，之后遇到它就合并两者所属的集合。

## 为什么成立

完整掩码相同表示可原字母替换。一个完整掩码等于另一个删位结果时对应增删，两个删位结果相同时对应替换。所有直接关联都能这样找到，共享键连接到同一代表即可保留连通性。

## Python 3 实现

```python
class Solution:
    def groupStrings(self, words):
        n = len(words)
        parent = list(range(n))
        size = [1] * n

        def root(i):
            while parent[i] != i:
                parent[i] = parent[parent[i]]
                i = parent[i]
            return i

        owner = {}
        groups = n
        for i, w in enumerate(words):
            mask = 0
            for ch in w:
                mask |= 1 << (ord(ch) - 97)
            bits = mask
            key = mask
            while True:
                idx = owner.setdefault(key, i)
                if idx != i:
                    a, b = root(i), root(idx)
                    if a != b:
                        if size[a] < size[b]:
                            a, b = b, a
                        parent[b] = a
                        size[a] += size[b]
                        groups -= 1
                if not bits:
                    break
                bit = bits & -bits
                key = mask ^ bit
                bits -= bit
        return [groups, max(size)]
```

时间为 O((n + L) α(n))，L 为总字母数，辅助空间为 O(n + L)。

## 边界与验证

空掩码可把所有单字母词连到一起。相同字母集的多个单词各占一个节点，不能丢失重数。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

位运算 · 并查集 · 数组 · 哈希表

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
