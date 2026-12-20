# 1404. 将二进制表示减到 1 的步骤数

[力扣中国站原题](https://leetcode.cn/problems/number-of-steps-to-reduce-a-number-in-binary-representation-to-one/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1401-1500.md)

二进制正数为偶数时除以二，为奇数时加一，求到达一所需步数。

## 从最低位追踪进位

保留最高位，从低到高考察当前位与进位的和。若为奇数要先加一再右移，若为偶数直接移除。

## 为什么成立

当前位和可能是零、一或二。一需要两步并产生进位，零和二只需一步且分别保持进位为零和一。最后最高位若变成二，还需再除以二。

## Python 3 实现

```python
class Solution:
    def numSteps(self, s):
        steps = carry = 0
        for i in range(len(s) - 1, 0, -1):
            if (s[i] == "1") != bool(carry):
                steps += 2
                carry = 1
            else:
                steps += 1
        return steps + carry
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

输入本身为一时循环为空。全一串低位的加一会把进位传到最高位。

本地通过 3 组公开输入和 82 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

位运算 · 字符串 · 模拟

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
