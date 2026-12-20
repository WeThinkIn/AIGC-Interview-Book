# LCR 002. 二进制求和

[力扣中国站原题](https://leetcode.cn/problems/JFETK5/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/LCR.md)

求两个非负二进制字符串的和，结果也用二进制表示。

## 利用二进制与整数块的直接转换

把两个二进制串按基数 2 解析为 Python 整数，求和后按 b 格式输出。二进制与整数内部的二进制块可以直接对应。

## 为什么成立

第 i 个低位的权值为 2ⁱ。解析、整数加法和重新编码保持该权值定义，因此输出就是二进制和。CPython 的二进制转换不经过十进制字符串。

## Python 3 实现

```python
class Solution:
    def addBinary(self, a: str, b: str) -> str:
        return format(int(a, 2) + int(b, 2), "b")
```

时间为 O(m+n) 位操作量级，辅助空间为 O(m+n) 位。

## 边界与验证

整数并非固定宽度，不能把空间写成常数。如果面试禁止整体转换，可从最低位逐位相加并维护一位进位。

本地通过 2 组公开输入和 101 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

位运算 · 数学 · 字符串 · 模拟

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
