# 1221. 分割平衡字符串

[力扣中国站原题](https://leetcode.cn/problems/split-a-string-in-balanced-strings/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1201-1300.md)

将左右两种字符数量相等的字符串分成尽量多的连续平衡段。

## 在左右字符数量差归零时立即切分

扫描时把左字符计为一，右字符计为负一，每当累计和为零就多得到一段。

## 为什么成立

任何平衡分段的所有段尾都对应累计和为零的位置。反过来，相邻两个零点之间数量差为零，所以在全部零点切分即可达到上界。

## Python 3 实现

```python
class Solution:
    def balancedStringSplit(self, s):
        diff = total = 0
        for c in s:
            diff += 1 if c == "L" else -1
            if not diff:
                total += 1
        return total
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

题目保证整个输入平衡，最后一个零点也要计数。

本地通过 3 组公开输入和 68 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

贪心 · 字符串 · 计数

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
