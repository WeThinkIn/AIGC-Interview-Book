# 2119. 反转两次的数字

[力扣中国站原题](https://leetcode.cn/problems/a-number-after-a-double-reversal/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2101-2200.md)

判断一个非负整数按十进制数位反转两次后是否与原数相同。

## 检查第一次反转是否丢失末尾零

若原数为零直接成立。其余情况只检查个位是否非零。

## 为什么成立

正整数尾部的零反转后成为前导零，整数表示会丢弃它们，无法再恢复。若末位非零，反转两次完整保留并还原所有数位。

## Python 3 实现

```python
class Solution:
    def isSameAfterReversals(self, num):
        return num == 0 or num % 10 != 0
```

时间为 O(1)，辅助空间为 O(1)。

## 边界与验证

零本身无论反转几次都仍为零。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数学

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
