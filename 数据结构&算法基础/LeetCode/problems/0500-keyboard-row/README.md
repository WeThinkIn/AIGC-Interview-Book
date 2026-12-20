# 500. 键盘行

[力扣中国站原题](https://leetcode.cn/problems/keyboard-row/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0401-0500.md)

[本题判题记录](https://leetcode.cn/problems/keyboard-row/submissions/764052562/)已核对 28/28 个用例。运行时间 0 ms，击败 **100.00%**，内存 18.9 MB，击败 98.10%。 [查看同语言对比](../../官方判题.md)

筛出只使用英文键盘同一行字母就能输入的单词。

## 将字母映射为键盘行号

先建立小写字母到行号的固定映射。每个词转成小写后收集行号，若只有一个不同值就保留原词。

## 为什么成立

所有字符都来自同一行，等价于其行号集合恰有一个元素，逐词筛选即可。

## Python 3 实现

```python
class Solution:
    def findWords(self, words):
        row = {
            c: i
            for i, line in enumerate(("qwertyuiop", "asdfghjkl", "zxcvbnm"))
            for c in line
        }
        return [w for w in words if len({row[c] for c in w.lower()}) == 1]
```

时间为 O(S)，S 为所有单词字符总数，辅助空间为 O(L)，L 为最长单词长度。

## 边界与验证

大小写只在判定时统一。返回时保留原单词的大小写与出现顺序。

本地通过 3 组公开输入和 65 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

数组 · 哈希表 · 字符串

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
