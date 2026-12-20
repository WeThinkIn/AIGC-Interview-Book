# 1209. 删除字符串中的所有相邻重复项 II

[力扣中国站原题](https://leetcode.cn/problems/remove-all-adjacent-duplicates-in-string-ii/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1201-1300.md)

反复消除连续 k 个相同字母，返回所有可能的连锁消除完成后的字符串。

## 以连续段为单位维护消除栈

栈内逐段记录字符与长度。相同字符加入栈顶段，不同字符新开一段，某段长度达到 k 时完整弹出。

## 为什么成立

已读前缀不存在尚可消除的整段，新字符只可能让最后一段达到长度 k。弹出后，旧栈顶可以与将来的相同字符继续合并。

## Python 3 实现

```python
class Solution:
    def removeDuplicates(self, s, k):
        stack = []
        for c in s:
            if stack and stack[-1][0] == c:
                stack[-1][1] += 1
                if stack[-1][1] == k:
                    stack.pop()
            else:
                stack.append([c, 1])
        return "".join(c * n for c, n in stack)
```

时间为 O(n)，辅助空间为 O(n)。

## 边界与验证

超过 k 的连续段可以分批消除。最后按剩余次数展开各段即可。

本地通过 3 组公开输入和 68 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

栈 · 字符串

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
