# 1342. 将数字变成 0 的操作次数

[力扣中国站原题](https://leetcode.cn/problems/number-of-steps-to-reduce-a-number-to-zero/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1301-1400.md)

按奇数减一、偶数除以二的规则，求变成零的操作次数。

## 分别计算减一和右移的次数

二进制表示中每一个 1 都对应一次减一操作。除最高位外，每个位置还要通过一次右移消去。

## 为什么成立

奇数减一只会把最低的一清零，不影响更高位。右移丢掉已清零的位，直到最高位被清零后立刻结束。

## Python 3 实现

```python
class Solution:
    def numberOfSteps(self, num):
        return num.bit_count() + max(0, num.bit_length() - 1)
```

时间为 O(1)，固定字长，辅助空间为 O(1)。

## 边界与验证

零的位长为零，右移次数下限也是零。

本地通过 3 组公开输入和 84 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

位运算 · 数学

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
