# 748. 最短补全词

[力扣中国站原题](https://leetcode.cn/problems/shortest-completing-word/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0701-0800.md)

[本题判题记录](https://leetcode.cn/problems/shortest-completing-word/submissions/764156543/)已核对 102/102 个用例。运行时间 3 ms，击败 **95.68%**，内存 19.4 MB，击败 43.17%。 [查看同语言对比](../../官方判题.md)

忽略车牌的非字母和大小写，找到包含全部需求字母及其次数的最短单词。

## 只核对车牌中出现过的字母

先把车牌字母转成小写并计数，按输入顺序检查每个可能更短的候选词，所有需求都达标才更新答案。

## 为什么成立

满足需求等价于每个字母的出现次数都不少于所需次数，顺序无关。等长不更新保证保留最早的词。

## Python 3 实现

```python
from collections import Counter


class Solution:
    def shortestCompletingWord(self, licensePlate, words):
        need = Counter(c for c in licensePlate.lower() if c.isalpha())
        best = None
        for word in words:
            if best is not None and len(word) >= len(best):
                continue
            if all(word.count(c) >= k for c, k in need.items()):
                best = word
        return best
```

时间为 O(Ld)，L 为候选词总长度，d 为不同需求字母数，至多七，辅助空间为 O(d)。

## 边界与验证

同一字母可以重复要求。只有数字和空格的车牌对候选没有字母限制。

本地通过 2 组公开输入和 45 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

数组 · 哈希表 · 字符串

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
