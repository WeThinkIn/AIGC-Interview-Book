# 211. 添加与搜索单词 - 数据结构设计

[返回保留目录](../README.md) · [原有版本与官网成绩](../../first600/211/README.md) · [源码](variant.py) · [本地记录](verification.json)

## 按长度和字符位置建立倒排表

每种长度的单词分开编号。插入时把该单词的编号位写到各个字符位置的位集中，查询时只交集非通配符位置。仍有置位就存在匹配。设同长度单词有 N 个、单词长 L、机器字宽 w，读写最坏时间 O(L⌈N/w⌉)。固定字母表下每个长度组最多用 O(L⌈N/w⌉) 个字，适合查询密集的词典。

该 Python 3 版本已通过 1 组公开样例和 100 组补充测试。它在本次题单缩小前完成，未提交官网，不参与官网成绩排序。

```python
class WordDictionary:
    def __init__(self):
        self.buckets = {}

    def addWord(self, word):
        n = len(word)
        if n not in self.buckets:
            self.buckets[n] = [0, [{} for _ in word]]
        group = self.buckets[n]
        bit = 1 << group[0]
        group[0] += 1
        for table, ch in zip(group[1], word):
            table[ch] = table.get(ch, 0) | bit

    def search(self, word):
        group = self.buckets.get(len(word))
        if group is None:
            return False
        mask = -1
        for table, ch in zip(group[1], word):
            if ch == ".":
                continue
            mask &= table.get(ch, 0)
            if not mask:
                return False
        return True
```
