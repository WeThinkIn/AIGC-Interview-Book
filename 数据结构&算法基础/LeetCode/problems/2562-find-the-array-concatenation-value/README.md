# 2562. 找出数组的串联值

[力扣中国站原题](https://leetcode.cn/problems/find-the-array-concatenation-value/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2501-2600.md)

反复串联数组首尾两个数并求和，最后单独剩下的数直接相加。

## 首尾相向并按右侧位数平移

按对称下标取数，根据右侧数的十进制位数，把左侧数乘以相应的十的幂后再加上右侧数。

## 为什么成立

移位腾出的低位恰好容纳右侧数字，得到的整数与十进制串联一致。对称下标依次对应每轮剩余的首尾。

## Python 3 实现

```python
class Solution:
    def findTheArrayConcVal(self, nums):
        total = 0
        n = len(nums)
        for i in range(n // 2):
            y = nums[-1 - i]
            total += nums[i] * 10 ** len(str(y)) + y
        return total + (nums[n // 2] if n % 2 else 0)
```

时间为 O(nd)，d 为整数最多位数，辅助空间为 O(d)。

## 边界与验证

奇数长度的中间元素单独加一次，不能和自己拼接。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 双指针 · 模拟

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
