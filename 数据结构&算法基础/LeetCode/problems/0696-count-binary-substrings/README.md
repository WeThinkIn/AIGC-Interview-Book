# 696. 计数二进制子串

[力扣中国站原题](https://leetcode.cn/problems/count-binary-substrings/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0601-0700.md)

[本题判题记录](https://leetcode.cn/problems/count-binary-substrings/submissions/764153799/)已核对 91/91 个用例。运行时间 54 ms，击败 **85.82%**，内存 19.5 MB，击败 30.50%。 [查看同语言对比](../../官方判题.md)

统计零和一数量相等、两种字符各自连续的非空子串。

## 累加相邻同字符段的较短长度

扫描连续相同字符的长度，每完成一段就把它与上一段长度的较小值计入总数。

## 为什么成立

每个合法子串只跨过一次零一分界线。在固定的分界线两侧各取一到较短段长度个字符，恰好穷尽全部可行长度。

## Python 3 实现

```python
class Solution:
    def countBinarySubstrings(self, s):
        prev = total = 0
        run = 1
        for i in range(1, len(s)):
            if s[i] == s[i - 1]:
                run += 1
            else:
                total += min(prev, run)
                prev, run = run, 1
        return total + min(prev, run)
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

最后一段后没有新字符触发结算，需要在返回前补上最后一对。

本地通过 2 组公开输入和 52 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

双指针 · 字符串

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
