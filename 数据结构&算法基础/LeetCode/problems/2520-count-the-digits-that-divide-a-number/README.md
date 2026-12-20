# 2520. 统计能整除数字的位数

[力扣中国站原题](https://leetcode.cn/problems/count-the-digits-that-divide-a-number/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2501-2600.md)

统计给定正整数中有多少个数位能整除原数。

## 对每个非零数位单独检查整除

遍历原数的十进制字符，把每个字符转成数字，计算原数除以该数字的余数是否为零。

## 为什么成立

每个位置恰好检查一次，余数为零等价于该位能够作为原数的因数。把各位置的布尔结果相加即可。

## Python 3 实现

```python
class Solution:
    def countDigits(self, num):
        return sum(num % int(c) == 0 for c in str(num))
```

时间为 O(d)，d 为数位数，辅助空间为 O(d)。

## 边界与验证

题面保证没有零数位。相同数字在多个位置出现时要重复计数。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数学

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
