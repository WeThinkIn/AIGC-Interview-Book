# 521. 最长特殊序列 Ⅰ

[力扣中国站原题](https://leetcode.cn/problems/longest-uncommon-subsequence-i/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0501-0600.md)

[本题判题记录](https://leetcode.cn/problems/longest-uncommon-subsequence-i/submissions/764053548/)已核对 41/41 个用例。运行时间 0 ms，击败 **100.00%**，内存 18.9 MB，击败 97.62%。 [查看同语言对比](../../官方判题.md)

找只属于两个字符串中一个的最长子序列长度。

## 直接比较两个完整字符串

相同就无解，否则选择长度较大的整个字符串。

## 为什么成立

长度不同，较长串不可能是较短串的子序列。等长时，若一串包含另一整串就必须逐位相同。整个较长串也已经达到长度上限。

## Python 3 实现

```python
class Solution:
    def findLUSlength(self, a, b):
        return -1 if a == b else max(len(a), len(b))
```

时间为 O(min(m,n))，辅助空间为 O(1)。

## 边界与验证

相等时所有子序列都共有，应返回负一。

本地通过 3 组公开输入和 50 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

字符串

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
