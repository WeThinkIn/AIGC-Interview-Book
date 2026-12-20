# 1073. 负二进制数相加

[力扣中国站原题](https://leetcode.cn/problems/adding-two-negabinary-numbers/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1001-1100.md)

将两个以负二为底的数字数组相加，返回没有多余前导零的结果。

## 按负二进制位权逐位相加

从两数组末尾读位，加入上一轮的进位。保留最低的奇偶位后，将剩余偶数除以负二作为下一次进位。

## 为什么成立

当前位的总值始终等于结果位加负二乘进位。向更高位传递这一进位保持了整体数值不变。

## Python 3 实现

```python
class Solution:
    def addNegabinary(self, arr1, arr2):
        i, j = len(arr1) - 1, len(arr2) - 1
        carry = 0
        ans = []
        while i >= 0 or j >= 0 or carry:
            if i >= 0:
                carry += arr1[i]
                i -= 1
            if j >= 0:
                carry += arr2[j]
                j -= 1
            digit = carry & 1
            ans.append(digit)
            carry = (carry - digit) // -2
        while len(ans) > 1 and ans[-1] == 0:
            ans.pop()
        ans.reverse()
        return ans
```

时间为 O(m+n)，辅助空间为 O(1)，不含输出。

## 边界与验证

进位可能为负，两个数组用尽后仍要继续处理。零只保留一位。

本地通过 3 组公开输入和 72 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 数学

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
