# 2553. 分割数组中数字的数位

[力扣中国站原题](https://leetcode.cn/problems/separate-the-digits-in-an-array/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2501-2600.md)

将数组中每个正数拆成各位数字，保持原有次序。

## 按原数组顺序展开十进制数位

依次读取各元素的十进制表示，并将每个字符转回单个数字。

## 为什么成立

外层遍历保持数组顺序，内层从最高位向最低位读，因此每一位都出现在正确位置。

## Python 3 实现

```python
class Solution:
    def separateDigits(self, nums):
        return [int(d) for x in nums for d in str(x)]
```

时间为 O(D)，D 为总位数，辅助空间为 O(d)，d 为最长数字的位数，不计输出。

## 边界与验证

数字中间或末尾出现的零都需保留。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 模拟

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
