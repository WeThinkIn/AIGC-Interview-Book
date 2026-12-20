# 583. 两个字符串的删除操作

[力扣中国站原题](https://leetcode.cn/problems/delete-operation-for-two-strings/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0501-0600.md)

[本题判题记录](https://leetcode.cn/problems/delete-operation-for-two-strings/submissions/764148573/)已核对 1306/1306 个用例。运行时间 3 ms，击败 **100.00%**，内存 19.1 MB，击败 91.47%。 [查看同语言对比](../../官方判题.md)

只允许删除字符，求使两个单词相同的最少操作数。

## 位集求最长公共子序列后计算删除量

把短串每个字符出现的位置编码为位集，按长串字符更新最长公共子序列的逐列增量。每保留一个公共字符，两侧各省一次删除。

## 为什么成立

公共子序列长度一行内每列最多增加一。新行的各次增加出现在旧增长区间内首个匹配点，最迟落在旧的增长位置。移位标出各区间开头，减法向首个可用位借位，再与原候选做掩码即可提取这些增长点。保留最长公共子序列使删除次数最少。

## Python 3 实现

```python
class Solution:
    def minDistance(self, word1, word2):
        if len(word1) < len(word2):
            word1, word2 = word2, word1
        masks = {}
        for i, c in enumerate(word2):
            masks[c] = masks.get(c, 0) | (1 << i)
        bits = 0
        for c in word1:
            x = masks.get(c, 0) | bits
            bits = x & ~(x - ((bits << 1) | 1))
        return len(word1) + len(word2) - 2 * bits.bit_count()
```

时间为 O(m⌈n/w⌉) 个机器字操作，n 为较短串长度，辅助空间为 O(σ⌈n/w⌉) 个机器字，σ 为字符种数。

## 边界与验证

两串完全相同时无需删除。位集宽度由较短串决定，w 表示机器字位数。

本地通过 2 组公开输入和 50 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

字符串 · 动态规划 · 最长公共子序列

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
