# 1796. 字符串中第二大的数字

[力扣中国站原题](https://leetcode.cn/problems/second-largest-digit-in-a-string/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1701-1800.md)

找出字母数字串中第二大的不同十进制数字。

## 在十位掩码中删掉最大数字

用十个位表示零到九是否出现。清除最高位后，新的最高位下标就是第二大值。

## 为什么成立

重复数字总是设置同一位。去掉最大的一个不同值后，剩余集合的最大值按定义就是第二大值。

## Python 3 实现

```python
class Solution:
    def secondHighest(self, s):
        seen = 0
        for c in s:
            if "0" <= c <= "9":
                seen |= 1 << (ord(c) - 48)
        if seen:
            seen ^= 1 << (seen.bit_length() - 1)
        return seen.bit_length() - 1
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

没有数字或只有一种数字时，剩余掩码位长为零，减一得到负一。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

哈希表 · 字符串

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
