# 58. 最后一个单词的长度

[力扣中国站原题](https://leetcode.cn/problems/length-of-last-word/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0001-0100.md)

[本题判题记录](https://leetcode.cn/problems/length-of-last-word/submissions/764034807/)已核对 60/60 个用例。运行时间 0 ms，击败 **100.00%**，内存 19 MB，击败 82.57%。 [查看同语言对比](../../官方判题.md)

求最后一个由非空格字符组成的单词的长度。

## 从末尾只扫描最后一个词

先从右侧跳过连续空格，将当前位置记作右开边界。再向左越过所有连续非空格字符。

## 为什么成立

第一次扫描排除了词后的空白，第二次停止在上一个分隔符之后或字符串开头。两个边界的差就是最后一段的长度。

## Python 3 实现

```python
class Solution:
    def lengthOfLastWord(self, s: str) -> int:
        end = len(s)
        while end and s[end - 1] == " ":
            end -= 1
        i = end
        while i and s[i - 1] != " ":
            i -= 1
        return end - i
```

时间为 最坏 O(n)，辅助空间为 O(1)。

## 边界与验证

字符串尾部可以有多个空格。直接按一个空格切分并取最后一项可能得到空字符串。

本地通过 3 组公开输入和 100 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

字符串

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
