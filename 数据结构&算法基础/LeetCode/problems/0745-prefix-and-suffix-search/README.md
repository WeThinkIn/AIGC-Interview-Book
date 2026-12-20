# 745. 前缀和后缀搜索

[力扣中国站原题](https://leetcode.cn/problems/prefix-and-suffix-search/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0701-0800.md)

[本题判题记录](https://leetcode.cn/problems/prefix-and-suffix-search/submissions/764156333/)已核对 17/17 个用例。运行时间 319 ms，击败 **100.00%**，内存 90.4 MB，击败 37.50%。 [查看同语言对比](../../官方判题.md)

支持查询同时满足给定前缀与后缀的最大单词下标。

## 预计算非空前后缀对的最大下标

从后往前遍历去重后的单词，枚举每个非空前缀与非空后缀的组合，第一次见到某个组合时记录下标。

## 为什么成立

查询能匹配某个单词当且仅当该前后缀组合出现在单词的枚举结果中。倒序扫描令首次写入的下标就是最大的合法下标。

## Python 3 实现

```python
class WordFilter:
    def __init__(self, words):
        self.lookup = {}
        seen = set()
        for i in range(len(words) - 1, -1, -1):
            w = words[i]
            if w in seen:
                continue
            seen.add(w)
            for j in range(1, len(w) + 1):
                prefix = w[:j]
                for k in range(len(w)):
                    self.lookup.setdefault((prefix, w[k:]), i)

    def f(self, pref, suff):
        return self.lookup.get((pref, suff), -1)
```

时间为 预处理 O(nL³)，查询 O(L) 期望，L 最多为七，辅助空间为 O(nL³)，包含切片字符存储。

## 边界与验证

前后缀允许重叠。这里利用了单词长度最多七的约束，以额外的索引空间换取快速查询。

本地通过 1 组公开输入和 45 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

设计 · 字典树 · 数组 · 哈希表

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
