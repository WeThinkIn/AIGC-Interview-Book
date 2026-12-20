# 1987. 不同的好子序列数目

[力扣中国站原题](https://leetcode.cn/problems/number-of-unique-good-subsequences/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1901-2000.md)

统计二进制串中不同的非空无前导零子序列，单独的零也合法。

## 分开维护以零和一结尾的不同合法子序列

只在递推中维护以一开头的串。读到新字符时，把它接到所有已有串后面，覆盖相同结尾类别。读到一还可以单独开始新串，最后另计是否出现过零。

## 为什么成立

固定末位后，去掉末位能唯一确定原串，因此从不同原串追加不会重复。旧的同末位子序列可把最后一个字符换到当前位置，已包含在本次更新中，不应再额外累加。

## Python 3 实现

```python
class Solution:
    def numberOfUniqueGoodSubsequences(self, binary):
        zero = one = 0
        seen = False
        for c in binary:
            if c == "0":
                zero = (zero + one) % 1000000007
                seen = True
            else:
                one = (zero + one + 1) % 1000000007
        return (zero + one + seen) % 1000000007
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

单独零不能参与后续扩展，否则会形成前导零。全零串的答案为一。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

字符串 · 动态规划

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
