# 1358. 包含所有三种字符的子字符串数目

[力扣中国站原题](https://leetcode.cn/problems/number-of-substrings-containing-all-three-characters/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1301-1400.md)

求同时包含 a、b、c 三种字符的连续子串个数。

## 三个最近出现位置确定合法起点数

固定右端点，更新三个字符最近的位置。把三个位置中最小的一个加一计入答案。

## 为什么成立

左端点不超过三个最近位置中的最小值时，每种字母至少出现一次。再向右移动就会失去最早的那种字母，因此合法起点恰为从零到最小位置。

## Python 3 实现

```python
class Solution:
    def numberOfSubstrings(self, s):
        last = [-1] * 3
        ans = 0
        for i, c in enumerate(s):
            last[ord(c) - 97] = i
            ans += min(last) + 1
        return ans
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

未出现的字母位置初始化为负一，在首次集齐三种字母前贡献为零。

本地通过 3 组公开输入和 84 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

哈希表 · 字符串 · 滑动窗口

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
