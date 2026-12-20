# 28. 找出字符串中第一个匹配项的下标

[力扣中国站原题](https://leetcode.cn/problems/find-the-index-of-the-first-occurrence-in-a-string/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0001-0100.md)

[本题判题记录](https://leetcode.cn/problems/find-the-index-of-the-first-occurrence-in-a-string/submissions/764033630/)已核对 88/88 个用例。运行时间 0 ms，击败 **100.00%**，内存 19 MB，击败 90.28%。 [查看同语言对比](../../官方判题.md)

求模式串在文本中首次出现的起点，找不到时返回 −1。

## 用字符串查找返回最左匹配

Python 的 str.find 直接实现最左匹配语义，避免在解释器中逐字符循环和为每个起点创建切片。n 是文本长度，m 是模式长度。

## 为什么成立

判断字符串相等时必须比较连续的 m 个字符。find 返回满足条件的最小下标，没有匹配时返回 −1。复杂度依赖具体解释器实现，CPython 会按输入规模选择查找策略。

## Python 3 实现

```python
class Solution:
    def strStr(self, haystack: str, needle: str) -> int:
        return haystack.find(needle)
```

时间为 CPython 3.11 下最坏 O(n+m)，辅助空间为 CPython 查找过程 O(1) 额外空间。

## 边界与验证

index 在未找到时会抛异常。若面试要求自行实现，可以用 KMP 的前缀函数回退，在 O(n+m) 时间和 O(m) 空间内求解。

本地通过 2 组公开输入和 100 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

双指针 · 字符串 · 字符串匹配 · KMP 算法

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
