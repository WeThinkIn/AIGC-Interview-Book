# 140. 单词拆分 II

[力扣中国站原题](https://leetcode.cn/problems/word-break-ii/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0101-0200.md)

[本题判题记录](https://leetcode.cn/problems/word-break-ii/submissions/764038080/)已核对 29/29 个用例。运行时间 0 ms，击败 **100.00%**，内存 18.9 MB，击败 100.00%。 [查看同语言对比](../../官方判题.md)

将字符串切成一个或多个字典单词，列出所有以空格分隔的合法句子。

## 把可拆分的后缀句子从右向左拼回来

按位置从后向前维护从该位置到末尾能构造的句子。枚举实际存在的单词长度，只在对应后缀可拆分且当前片段在字典中时拼接。

## 为什么成立

每个合法句子都有唯一的首个单词和余下的句子。末尾空串作为一种空拆法，给最后一个单词提供了终止状态。d 是不同词长数，w 是最大词长，L 是所有缓存句子的总字符数。

## Python 3 实现

```python
class Solution:
    def wordBreak(self, s, wordDict):
        words = set(wordDict)
        widths = sorted(set(map(len, words)))
        n = len(s)
        tails = [[] for _ in range(n + 1)]
        tails[n] = [""]
        for i in range(n - 1, -1, -1):
            for length in widths:
                j = i + length
                if j > n:
                    break
                if tails[j] and s[i:j] in words:
                    word = s[i:j]
                    tails[i].extend(
                        word + " " + rest if rest else word for rest in tails[j]
                    )
        return tails[0]
```

时间为 O(n·d·w+L)，辅助空间为 O(n+L+字典大小)。

## 边界与验证

空后缀与无法拆分的后缀必须区分。前者有一种空解，后者没有任何解。

本地通过 3 组公开输入和 64 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

字典树 · 记忆化 · 数组 · 哈希表

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
