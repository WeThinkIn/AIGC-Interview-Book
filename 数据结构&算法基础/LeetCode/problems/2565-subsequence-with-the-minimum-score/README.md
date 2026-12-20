# 2565. 最少得分子序列

[力扣中国站原题](https://leetcode.cn/problems/subsequence-with-the-minimum-score/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2501-2600.md)

从 t 删掉若干字符，使剩余串成为 s 的子序列，最小化被删下标的覆盖长度。

## 拼接最早结束的前缀和最晚开始的后缀

覆盖范围内的字符全部删掉也不会增加得分。先从右向左找 t 的每个可匹配后缀在 s 中最晚能从哪开始，再从左向右贪心匹配前缀，推进后缀起点直到两者不重叠。

## 为什么成立

前缀结束越早，给后缀留下的空间越大。配上能从该位置之后匹配的最长后缀，得到固定前缀长度下的最短删除段。遍历所有可匹配前缀即可取全局最小值。

## Python 3 实现

```python
class Solution:
    def minimumScore(self, s, t):
        m = len(t)
        pos = [-1] * m
        j = m - 1
        for i in range(len(s) - 1, -1, -1):
            if s[i] == t[j]:
                pos[j] = i
                j -= 1
                if j < 0:
                    return 0
        j += 1
        best = j
        p = 0
        for i, c in enumerate(s):
            if c != t[p]:
                continue
            p += 1
            while j < m and pos[j] <= i:
                j += 1
            best = min(best, j - p)
            if best == 0 or p == m:
                return 0
        return best
```

时间为 O(n+m)，辅助空间为 O(m)，m 为 t 的长度。

## 边界与验证

允许前缀或后缀为空。整个 t 本来就是子序列时，反向扫描即可返回零。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

双指针 · 字符串 · 二分查找

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
