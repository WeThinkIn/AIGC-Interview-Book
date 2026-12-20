# 1295. 统计位数为偶数的数字

[力扣中国站原题](https://leetcode.cn/problems/find-numbers-with-even-number-of-digits/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1201-1300.md)

求正整数数组中十进制位数为偶数的元素数量。

## 按十进制表示长度判断奇偶

逐个读取正整数的十进制字符串长度，将长度为偶数的情况累计。

## 为什么成立

正整数的标准十进制表示不含前导零与符号，字符串长度正好等于位数。

## Python 3 实现

```python
class Solution:
    def findNumbers(self, nums):
        return sum(len(str(x)) % 2 == 0 for x in nums)
```

时间为 O(S)，S 为十进制总位数，辅助空间为 O(d)，d 为最大位数。

## 边界与验证

末尾的零计入位数。输入仅含正整数，不需要扣除负号。

本地通过 2 组公开输入和 68 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 数学

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
