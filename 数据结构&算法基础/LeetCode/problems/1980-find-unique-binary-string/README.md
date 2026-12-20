# 1980. 找出不同的二进制字符串

[力扣中国站原题](https://leetcode.cn/problems/find-unique-binary-string/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1901-2000.md)

给定 n 个长度为 n 的二进制字符串，找出任意一个没有出现在其中的等长字符串。

## 逐行翻转对角线上的一位

输出第 i 位取第 i 个输入串第 i 位的反值。

## 为什么成立

构造结果与第 i 个输入串至少在第 i 位不同。该结论对全部输入串成立，因此一定没有出现过。

## Python 3 实现

```python
class Solution:
    def findDifferentBinaryString(self, nums):
        return "".join("1" if row[i] == "0" else "0" for i, row in enumerate(nums))
```

时间为 O(n)，辅助空间为 O(n) 拼接缓冲。

## 边界与验证

每个位置只需要读一个字符，无需先把所有输入转为整数或枚举二进制字符串。

本地通过 3 组公开输入和 65 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 哈希表 · 字符串 · 回溯

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
