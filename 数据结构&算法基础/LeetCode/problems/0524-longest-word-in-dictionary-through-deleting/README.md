# 524. 通过删除字母匹配到字典里最长单词

[力扣中国站原题](https://leetcode.cn/problems/longest-word-in-dictionary-through-deleting/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0501-0600.md)

[本题判题记录](https://leetcode.cn/problems/longest-word-in-dictionary-through-deleting/submissions/764053708/)已核对 31/31 个用例。运行时间 45 ms，击败 **94.64%**，内存 21.2 MB，击败 5.95%。 [查看同语言对比](../../官方判题.md)

从字典中选出能够由原串删字符得到的最长单词，同长选字典序最小者。

## 按候选优先级剪枝并贪心匹配

只匹配可能改进当前答案的单词。为它建立一个原串迭代器，逐个寻找下一个相同字符。

## 为什么成立

每次取最早的合法位置给后续保留了最多的字符。被跳过的单词即使能匹配也不优于已有结果，或长度已经超过原串。

## Python 3 实现

```python
class Solution:
    def findLongestWord(self, s, dictionary):
        best = ""
        for word in dictionary:
            if (
                len(word) > len(s)
                or len(word) < len(best)
                or (len(word) == len(best) and word >= best)
            ):
                continue
            it = iter(s)
            if all(c in it for c in word):
                best = word
        return best
```

时间为 O(dn)，d 为单词数，n 为原串长度，辅助空间为 O(1)。

## 边界与验证

每个候选单独建立迭代器，同一候选的所有字符共享这个迭代器，才能保证匹配顺序。

本地通过 2 组公开输入和 50 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

数组 · 双指针 · 字符串 · 排序

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
