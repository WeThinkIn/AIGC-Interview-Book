# 1486. 数组异或操作

[力扣中国站原题](https://leetcode.cn/problems/xor-operation-in-an-array/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1401-1500.md)

求从 start 开始每次加二的 n 个整数的异或结果。

## 拆开最低位与高位的连续整数异或

最低位一直相同，仅当项数为奇数时保留。其余高位右移一位后形成连续整数，用两次前缀异或相消。

## 为什么成立

连续整数从零开始的前缀异或按末值模四依次为末值、一、末值加一、零。高位和最低位异或各自独立，重新合并即可。

## Python 3 实现

```python
class Solution:
    def xorOperation(self, n, start):
        def prefix(x):
            return (x, 1, x + 1, 0)[x % 4]

        first = start >> 1
        high = prefix(first + n - 1) ^ prefix(first - 1)
        return (high << 1) | (start & n & 1)
```

时间为 O(1)，固定字长，辅助空间为 O(1)。

## 边界与验证

高位从零开始时前一个前缀的末值为负一，按模四得到零，恰好对应空前缀。

本地通过 2 组公开输入和 82 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

位运算 · 数学

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
