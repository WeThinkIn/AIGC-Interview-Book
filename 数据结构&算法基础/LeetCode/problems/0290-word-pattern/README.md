# 290. 单词规律

[力扣中国站原题](https://leetcode.cn/problems/word-pattern/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0201-0300.md)

[本题判题记录](https://leetcode.cn/problems/word-pattern/submissions/764043691/)已核对 45/45 个用例。运行时间 0 ms，击败 **100.00%**，内存 18.9 MB，击败 100.00%。 [查看同语言对比](../../官方判题.md)

判断模式中的字母和句子中的单词能否一一对应。

## 用不同配对数判断双射

分词后先检查数量，再比较不同字母数、不同单词数和对应位置组成的不同配对数。

## 为什么成立

每个字母至少参与一个配对，配对数等于字母数说明每个字母只能对应一个词。再要求与单词数相同，便可保证反向也唯一。

## Python 3 实现

```python
class Solution:
    def wordPattern(self, pattern, s):
        words = s.split()
        if len(words) != len(pattern):
            return False
        return len(set(pattern)) == len(set(words)) == len(set(zip(pattern, words)))
```

时间为 平均 O(n+m)，n、m 为两串长度，辅助空间为 O(n+m)。

## 边界与验证

必须先检查长度。直接用 zip 配对会丢掉较长一方的尾部。

本地通过 3 组公开输入和 100 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

哈希表 · 字符串

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
