# 2575. 找出字符串的可整除数组

[力扣中国站原题](https://leetcode.cn/problems/find-the-divisibility-array-of-a-string/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2501-2600.md)

依次判断每个十进制前缀能否被给定的正整数整除。

## 逐位计算十进制前缀余数

新增数字时把旧余数乘十，加上当前数字再取模。每次输出余数是否为零。

## 为什么成立

同余关系在乘十和加法下保持，保存旧前缀的余数即可准确求出新余数。

## Python 3 实现

```python
class Solution:
    def divisibilityArray(self, word, m):
        rem = 0
        ans = []
        for c in word:
            rem = (rem * 10 + ord(c) - 48) % m
            ans.append(int(rem == 0))
        return ans
```

时间为 O(n)，辅助空间为 O(1)，不计输出。

## 边界与验证

前导零也形成独立前缀。逐位处理无需把整个长串转成整数。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 数学 · 字符串

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
