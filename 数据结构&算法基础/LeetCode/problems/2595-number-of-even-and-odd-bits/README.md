# 2595. 奇偶位数

[力扣中国站原题](https://leetcode.cn/problems/number-of-even-and-odd-bits/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2501-2600.md)

统计二进制中下标为偶数和奇数的置位数量。

## 用交错掩码分离偶数位

用低位开始交替为一和零的掩码提取偶数位，再从全部置位数里减去偶数位数量。

## 为什么成立

每个置位的下标恰属于一种奇偶性，掩码只保留最低位起的第零、二、四等位置。

## Python 3 实现

```python
class Solution:
    def evenOddBit(self, n):
        even = (n & 0x5555).bit_count()
        return [even, n.bit_count() - even]
```

时间为 O(1)，按题设位宽，辅助空间为 O(1)。

## 边界与验证

最低位从零开始。固定十六位掩码覆盖题目给定的数值范围。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

位运算

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
