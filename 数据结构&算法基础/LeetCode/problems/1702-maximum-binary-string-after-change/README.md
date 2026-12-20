# 1702. 修改后的最大二进制字符串

[力扣中国站原题](https://leetcode.cn/problems/maximum-binary-string-after-change/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1701-1800.md)

允许把 00 改为 10，或把 10 改为 01，求能得到的最大二进制串。

## 把所有零合并到最靠右的可达位置

寻找首个零。把后续每个零向左移到当前首零旁，再把相邻两个零合并，原来的首零位置变成一，保留的零向右移动一格。

## 为什么成立

操作不能消除最后一个零。首零向右移动只能靠消耗另一个零并且每次至多移动一格。因此首零最远达到初始下标加零数减一，上述做法恰能达到，其他位全为一。

## Python 3 实现

```python
class Solution:
    def maximumBinaryString(self, binary):
        z = binary.count("0")
        if z < 2:
            return binary
        pos = binary.index("0") + z - 1
        return "1" * pos + "0" + "1" * (len(binary) - pos - 1)
```

时间为 O(n)，辅助空间为 O(n)，含字符串构造。

## 边界与验证

没有零或只有一个零时原串已经最大。最终串的长度保持不变。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

贪心 · 字符串

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
