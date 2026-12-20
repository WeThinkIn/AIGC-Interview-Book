# 1017. 负二进制转换

[力扣中国站原题](https://leetcode.cn/problems/convert-to-base-2/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1001-1100.md)

将非负整数表示成以负二为底、数字只含零和一的字符串。

## 按奇偶确定负二进制最低位

最低位必为原数的奇偶位，减去该位后恰好能被负二整除。对商重复这个过程再倒序输出。

## 为什么成立

每一步都满足当前值等于负二乘下一值加当前位。递推展开就得到完整数位表达，商的绝对值不断缩小，最终归零。

## Python 3 实现

```python
class Solution:
    def baseNeg2(self, n):
        if n == 0:
            return "0"
        digits = []
        while n:
            bit = n & 1
            digits.append(str(bit))
            n = (n - bit) // -2
        return "".join(reversed(digits))
```

时间为 O(log(n+1))，辅助空间为 O(log(n+1))。

## 边界与验证

中间商可能为负数，取最低位仍能得到零或一。零需单独返回一个字符。

本地通过 3 组公开输入和 72 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数学

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
