# 316. 去除重复字母

[力扣中国站原题](https://leetcode.cn/problems/remove-duplicate-letters/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0301-0400.md)

[本题判题记录](https://leetcode.cn/problems/remove-duplicate-letters/submissions/764044412/)已核对 290/290 个用例。运行时间 1 ms，击败 **90.53%**，内存 19.1 MB，击败 62.23%。 [查看同语言对比](../../官方判题.md)

删除重复字母并保持子序列顺序，使每种字母恰出现一次且结果字典序最小。

## 用末次出现位置约束单调栈

预先记录每个字母最后一次出现的位置。读到尚未选中的较小字母时，若栈顶更大且以后还能取到，就弹掉它。

## 为什么成立

把更大的栈顶延后可以让更小的当前字母提前，且不会丢掉必需字符。无法弹出时，该位置要么已经较小，要么再删除就会永久失去某个字母。

## Python 3 实现

```python
class Solution:
    def removeDuplicateLetters(self, s):
        last = {c: i for i, c in enumerate(s)}
        seen = set()
        out = []
        for i, c in enumerate(s):
            if c in seen:
                continue
            while out and out[-1] > c and last[out[-1]] > i:
                seen.remove(out.pop())
            out.append(c)
            seen.add(c)
        return "".join(out)
```

时间为 O(n)，辅助空间为 O(Σ)，Σ 为不同字母数。

## 边界与验证

栈中已有当前字母时直接跳过。弹栈的同时要取消已选标记，允许后续重新加入。

本地通过 2 组公开输入和 75 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

栈 · 贪心 · 字符串 · 单调栈

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
