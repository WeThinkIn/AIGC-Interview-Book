# 677. 键值映射

[力扣中国站原题](https://leetcode.cn/problems/map-sum-pairs/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0601-0700.md)

[本题判题记录](https://leetcode.cn/problems/map-sum-pairs/submissions/764152680/)已核对 35/35 个用例。运行时间 0 ms，击败 **100.00%**，内存 19 MB，击败 100.00%。 [查看同语言对比](../../官方判题.md)

支持插入或覆盖键值，并查询带有给定前缀的所有键值之和。

## 在字典树上累加键值变化量

每次插入先用新值减去旧值得到增量，沿着键的字典树路径把增量加到各个经过节点上。

## 为什么成立

一个键只会影响自己的全部前缀，且对每个前缀的影响都是同一个增量。查询定位到末节点，直接读取其累计值。

## Python 3 实现

```python
class MapSum:
    def __init__(self):
        self.values = {}
        self.root = {}

    def insert(self, key, val):
        delta = val - self.values.get(key, 0)
        self.values[key] = val
        node = self.root
        for c in key:
            node = node.setdefault(c, {})
            node[""] = node.get("", 0) + delta

    def sum(self, prefix):
        node = self.root
        for c in prefix:
            if c not in node:
                return 0
            node = node[c]
        return node.get("", 0)
```

时间为 每次操作期望 O(L)，辅助空间为 O(S)。

## 边界与验证

覆盖旧键时不能再次加整个新值。S 是所有不同键的总长度，L 是本次键或前缀的长度。

本地通过 1 组公开输入和 90 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

设计 · 字典树 · 哈希表 · 字符串

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
