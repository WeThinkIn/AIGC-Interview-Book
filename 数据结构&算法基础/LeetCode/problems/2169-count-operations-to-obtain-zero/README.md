# 2169. 得到 0 的操作数

[力扣中国站原题](https://leetcode.cn/problems/count-operations-to-obtain-zero/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2101-2200.md)

反复从较大数中减去较小数，直到有一个数变成零，求所需操作次数。

## 用整除合并连续减法

每轮把较大数除以较小数，将商加到答案中，以余数替换较大数，然后继续。

## 为什么成立

若较大数等于 q 倍较小数加余数，就能连续减 q 次，且在这些操作之前还不需要交换大小关系。一次取余精确复现这一整段。

## Python 3 实现

```python
class Solution:
    def countOperations(self, num1, num2):
        steps = 0
        while num1 and num2:
            if num1 < num2:
                num1, num2 = num2, num1
            q, num1 = divmod(num1, num2)
            steps += q
        return steps
```

时间为 O(log(min(a,b)+1) + 1)，辅助空间为 O(1)。

## 边界与验证

初始存在零时不做操作。两数相等时一次减法结束。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数学 · 模拟

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
