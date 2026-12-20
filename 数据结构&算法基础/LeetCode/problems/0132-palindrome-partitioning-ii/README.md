# 132. 分割回文串 II

[力扣中国站原题](https://leetcode.cn/problems/palindrome-partitioning-ii/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0101-0200.md)

[本题判题记录](https://leetcode.cn/problems/palindrome-partitioning-ii/submissions/764037780/)已核对 37/37 个用例。运行时间 350 ms，击败 **90.93%**，内存 19.1 MB，击败 91.71%。 [查看同语言对比](../../官方判题.md)

使每段都是回文，求分割整个字符串需要的最少切分次数。

## 从回文中心向两边扩展并松弛前缀切分数

依次扫描奇数和偶数回文中心。发现一段回文时，使用其左边前缀的最少切分数加一更新当前右端。

## 为什么成立

开始处理一段回文时，左侧前缀中所有可能的末段中心都更靠左，已经处理完毕。枚举全部回文中心就覆盖了每一个可能的末段。

## Python 3 实现

```python
class Solution:
    def minCut(self, s):
        n = len(s)
        if s == s[::-1]:
            return 0
        cuts = list(range(-1, n))
        for mid in range(n):
            for left, right in ((mid, mid), (mid - 1, mid)):
                while left >= 0 and right < n and s[left] == s[right]:
                    cand = cuts[left] + 1
                    if cand < cuts[right + 1]:
                        cuts[right + 1] = cand
                    left -= 1
                    right += 1
        return cuts[n]
```

时间为 O(n²)，辅助空间为 O(n)。

## 边界与验证

把空前缀的代价设为负一，这样从首字符开始的回文不需要额外切一刀。

本地通过 3 组公开输入和 85 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

字符串 · 动态规划

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
