# 472. 连接词

[力扣中国站原题](https://leetcode.cn/problems/concatenated-words/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0401-0500.md)

[本题判题记录](https://leetcode.cn/problems/concatenated-words/submissions/764051219/)已核对 43/43 个用例。运行时间 118 ms，击败 **97.14%**，内存 21.1 MB，击败 88.57%。 [查看同语言对比](../../官方判题.md)

找出能由至少两个更短词拼接而成的输入单词。

## 沿可分割前缀尝试已有单词长度

将全部单词放入集合并记录出现过的长度。每次从已能拆分的前缀末尾出发，尝试所有可行的短词长度，若命中词典就标记新的结束位置。

## 为什么成立

每条前缀转移恰好追加一个真实短词。任一合法拆分的所有边界都会按从小到大的顺序被标记，因此最后位置可达与存在拆分等价。

## Python 3 实现

```python
class Solution:
    def findAllConcatenatedWordsInADict(self, words):
        words_set = set(words)
        lengths = sorted(set(map(len, words)))
        answer = []
        for word in words:
            n = len(word)
            good = [False] * (n + 1)
            good[0] = True
            for i in range(n):
                if not good[i]:
                    continue
                for size in lengths:
                    j = i + size
                    if j > n or size == n:
                        break
                    if word[i:j] in words_set:
                        good[j] = True
                if good[n]:
                    answer.append(word)
                    break
        return answer
```

时间为 最坏 O(ΣL³)，L 为各单词长度，辅助空间为 O(N+Lmax)，N 为单词数。

## 边界与验证

禁止长度等于原词的转移，以免把词本身算作组合。切片与字符串哈希要计入最坏时间。

本地通过 2 组公开输入和 65 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

深度优先搜索 · 字典树 · 数组 · 字符串

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
