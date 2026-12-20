# 1822. 数组元素积的符号

[力扣中国站原题](https://leetcode.cn/problems/sign-of-the-product-of-an-array/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1801-1900.md)

返回整数数组所有元素相乘后的符号。

## 只跟踪负数奇偶和零值

初始符号为正。遇到负数翻转符号，遇到零立即结束。

## 为什么成立

正数保持乘积符号，负数会翻转它，零会使整个乘积归零。逐项更新得到与实际相乘相同的符号。

## Python 3 实现

```python
class Solution:
    def arraySign(self, nums):
        ans = 1
        for x in nums:
            if not x:
                return 0
            if x < 0:
                ans = -ans
        return ans
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

不需要计算大整数乘积。零出现在任何位置结果都相同。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 数学

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
