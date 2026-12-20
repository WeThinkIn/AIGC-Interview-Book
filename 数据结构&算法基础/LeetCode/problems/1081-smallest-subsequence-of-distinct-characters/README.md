# 1081. 不同字符的最小子序列

[力扣中国站原题](https://leetcode.cn/problems/smallest-subsequence-of-distinct-characters/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1001-1100.md)

从原串中选取每种不同字母恰好一次，得到字典序最小的子序列。

## 用最后出现位置控制单调栈回退

预先记录各字母最后一次出现的位置。首次选入更小字母时，把末尾较大且未来还能补上的字母弹出，再加入当前字符。

## 为什么成立

弹出的字符可以在后面重新取得，且把较小字符放到更前面会严格改善字典序。遇到不能再补的字符就必须保留它，否则无法集齐所有字母。

## Python 3 实现

```python
class Solution:
    def smallestSubsequence(self, s):
        last = {c: i for i, c in enumerate(s)}
        seen = set()
        ans = []
        for i, c in enumerate(s):
            if c in seen:
                continue
            while ans and ans[-1] > c and last[ans[-1]] > i:
                seen.remove(ans.pop())
            ans.append(c)
            seen.add(c)
        return "".join(ans)
```

时间为 O(n)，辅助空间为 O(Σ)。

## 边界与验证

已在栈中的字母直接跳过，弹出时同步移除集合标记。Σ 是字母表大小。

本地通过 2 组公开输入和 72 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

栈 · 贪心 · 字符串 · 单调栈

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
