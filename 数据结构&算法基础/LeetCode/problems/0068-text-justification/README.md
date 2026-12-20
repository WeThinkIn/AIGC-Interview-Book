# 68. 文本左右对齐

[力扣中国站原题](https://leetcode.cn/problems/text-justification/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0001-0100.md)

[本题判题记录](https://leetcode.cn/problems/text-justification/submissions/764035267/)已核对 30/30 个用例。运行时间 0 ms，击败 **100.00%**，内存 19.2 MB，击败 47.21%。 [查看同语言对比](../../官方判题.md)

每行贪心放入尽量多的单词，普通行两端对齐，最后一行左对齐。

## 先确定每行单词数，再均分空格

累加单词字母数，加入下一个词时同时为每个间隙预留一格。行内单词确定后，将剩余空格按间隙数整除，余下的空格依次分给左侧间隙。

## 为什么成立

若再放一个单词会超过行宽，当前分行恰好满足尽量多放的要求。整除和取余让间距最多差一格，且较宽间距全部位于左边。

## Python 3 实现

```python
class Solution:
    def fullJustify(self, words: list[str], maxWidth: int) -> list[str]:
        lines = []
        i = 0
        while i < len(words):
            letters = len(words[i])
            j = i + 1
            while j < len(words) and letters + j - i + len(words[j]) <= maxWidth:
                letters += len(words[j])
                j += 1
            gaps = j - i - 1
            if not gaps or j == len(words):
                line = " ".join(words[i:j]).ljust(maxWidth)
            else:
                width, extra = divmod(maxWidth - letters, gaps)
                parts = [words[i]]
                for gap in range(gaps):
                    parts.append(" " * (width + (gap < extra)))
                    parts.append(words[i + gap + 1])
                line = "".join(parts)
            lines.append(line)
            i = j
        return lines
```

时间为 O(L)，L 为输出总字符数，辅助空间为 O(W)，W 为行宽。

## 边界与验证

只有一个单词的非末行没有可分配的间隙，要在末尾补空格。最后一行的词间固定一个空格。

本地通过 3 组公开输入和 100 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

数组 · 字符串 · 模拟

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
