# 14. 最长公共前缀

[力扣中国站原题](https://leetcode.cn/problems/longest-common-prefix/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0001-0100.md)

[本题判题记录](https://leetcode.cn/problems/longest-common-prefix/submissions/764033353/)已核对 126/126 个用例。运行时间 0 ms，击败 **100.00%**，内存 19.2 MB，击败 37.48%。 [查看同语言对比](../../官方判题.md)

寻找一组字符串共同拥有的最长开头。

## 只比较字典序的两端

先求字典序最小和最大的两个字符串，再从左到右检查这两个字符串的相同部分。

## 为什么成立

所有共享给定前缀的字符串在字典序中组成一个连续区间。两端都有的前缀，中间元素也都具有。两端不同的下一位已经证明不能继续延伸。L 为总字符数。

## Python 3 实现

```python
class Solution:
    def longestCommonPrefix(self, strs: list[str]) -> str:
        lo, hi = min(strs), max(strs)
        for i, (a, b) in enumerate(zip(lo, hi)):
            if a != b:
                return lo[:i]
        return lo[: min(len(lo), len(hi))]
```

时间为 O(L + n)，辅助空间为 O(1)，不含输出。

## 边界与验证

若一个字符串为空，结果也为空。数组只含一个字符串时返回它本身。

本地通过 2 组公开输入和 100 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

字典树 · 数组 · 字符串

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
