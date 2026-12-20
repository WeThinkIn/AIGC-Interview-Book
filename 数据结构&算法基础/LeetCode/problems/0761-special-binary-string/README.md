# 761. 特殊的二进制字符串

[力扣中国站原题](https://leetcode.cn/problems/special-binary-string/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0701-0800.md)

交换相邻的特殊二进制子串，使最终结果按字典序尽量大。

## 递归整理配对区间并降序拼接

把一视为左括号、零视为右括号。每次余额第一次归零时切出一段，递归优化其内部，然后将同层各段按字典序从大到小排列。

## 为什么成立

任何合法交换都对应同一深度的若干完整相邻段换序，不改变嵌套层次。最小完整段不能互为真前缀，所以将较大的段放在前面一定使拼接结果更大。

## Python 3 实现

```python
class Solution:
    def makeLargestSpecial(self, s):
        parts = []
        balance = start = 0
        for i, c in enumerate(s):
            balance += 1 if c == "1" else -1
            if balance == 0:
                inside = self.makeLargestSpecial(s[start + 1 : i])
                parts.append("1" + inside + "0")
                start = i + 1
        return "".join(sorted(parts, reverse=True))
```

时间为 O(n² log(n+1)) 保守上界，辅助空间为 O(n²) 最坏，含递归切片。

## 边界与验证

段内可能为空，空串自然返回空结果。只能在相同嵌套层次之间排序。

本地通过 2 组公开输入和 22 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

字符串 · 分治 · 排序

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
