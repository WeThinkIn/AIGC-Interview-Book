# 989. 数组形式的整数加法

[力扣中国站原题](https://leetcode.cn/problems/add-to-array-form-of-integer/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0901-1000.md)

用高位在前的数字数组表示非负整数，求它与正整数 k 的和。

## 将待加整数作为持续进位

从最低位起，把 k 与当前位相加，除以十的余数写回原位，商作为剩余高位要加的数。若仍有进位就生成新的前缀。

## 为什么成立

余数确定当前位，商恰好是上一位的新增量。每轮处理完的低位都不会再被高位影响。

## Python 3 实现

```python
class Solution:
    def addToArrayForm(self, num, k):
        i = len(num) - 1
        while i >= 0 and k:
            k, num[i] = divmod(k + num[i], 10)
            i -= 1
        if not k:
            return num
        head = []
        while k:
            k, d = divmod(k, 10)
            head.append(d)
        head.reverse()
        head.extend(num)
        return head
```

时间为 O(n+log(k+1))，辅助空间为 O(1)，不含返回数组。

## 边界与验证

允许原地改动输入。无需把超长数组转成整数，进位提前用尽时高位直接保留。

本地通过 3 组公开输入和 75 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 数学

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
