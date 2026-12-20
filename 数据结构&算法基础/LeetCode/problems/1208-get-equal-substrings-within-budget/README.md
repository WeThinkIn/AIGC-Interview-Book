# 1208. 尽可能使字符串相等

[力扣中国站原题](https://leetcode.cn/problems/get-equal-substrings-within-budget/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1201-1300.md)

替换对应字符的代价是编码差的绝对值，求总成本不超过预算的最长连续区间。

## 以可承受的最大长度滑动窗口

每加入一个新位置就扣除代价。若当前长度超过预算允许的范围，只移出最左一项，延续此前已经达到的最大长度。

## 为什么成立

右端向右一位，最优长度至多增加一。新窗口恰好是唯一可能增加长度的候选，失败时保持原长度即可。所有代价非负，之前的最优长度仍然有效。

## Python 3 实现

```python
class Solution:
    def equalSubstring(self, s, t, maxCost):
        left = 0
        for i, x in enumerate(s):
            maxCost -= abs(ord(x) - ord(t[i]))
            if maxCost < 0:
                maxCost += abs(ord(s[left]) - ord(t[left]))
                left += 1
        return len(s) - left
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

零代价字符可无条件延长合法窗口。使用惰性收缩仅保证最终长度，最后一个窗口本身可能仍超预算。

本地通过 3 组公开输入和 68 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

字符串 · 二分查找 · 前缀和 · 滑动窗口

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
